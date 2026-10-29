"""Stage 5c (PLAN.md): myocardium / scar thresholds from a fully nested CV instead of the 11-patient
inner validation.

Pre-registration: JOURNAL.md, "этап 5c — пороги по полностью вложенной CV; ПРЕДРЕГИСТРАЦИЯ".

For outer fold k of ``cv_nocmr_s<S>`` only its 84 EMIDEC + MyoPS patients (train 73 + val 11) are used:

* they are split into 4 inner parts (stratified by dataset and ground-truth scar, seed
  ``split_seed*100 + k + 31``); per part j an inner cascade (MyoSegNet + ScarSegNet, the cv_nocmr recipe)
  is trained on the other ~63 patients and predicts its part with detector v2 of outer fold k;
* on the ~84 inner out-of-fold patients per-patient counts (intersection / predicted / truth, original
  geometry) are taken on the threshold grid, and the thresholds are picked with the rule of
  ``inference.tune_thresholds`` (myocardium: mean Dice of all; scar: mean Dice of the ``Case_P``
  patients, then fewer ``Case_N`` with false scar, then closeness to 0.5);
* the thresholds are applied to the already trained outer cascade ``cv_nocmr_s<S>/fold_k`` (not
  retrained), which scores its held-out patients -> ``<out>/oof_scores.csv``.

Patients of fold k never enter the choice of its thresholds.  Test sets are not touched.

Interruptible: Ctrl+C or ``<out>/STOP``; the same command resumes.

    python -I scripts/v4_nested_thresholds.py --train-seed 2026 --out outputs/v4/cv_nested_s2026
    python -I scripts/v4_nested_thresholds.py --out outputs/v4/cv_nested_s2026 --status
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import (AsyncWriter, StageCheckpointer, StopController,  # noqa: E402
                                      StopRequested, atomic_write_json)
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from,  # noqa: E402
                                    decode_label, load_case, manifest_records, set_pad_mode)
from cardiomri_gpu.determinism import RunContext, seed_everything  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_volume_physical  # noqa: E402
from cardiomri_gpu.models import build_models  # noqa: E402
from cardiomri_gpu.postprocess import predict_and_describe, score  # noqa: E402
from cardiomri_gpu.resources import peak_rss_mb  # noqa: E402
from cardiomri_gpu.runlog import RunLogger  # noqa: E402
from v4_cv import CENTRE_RULE, LGE, MANIFEST, PAD_MODE, ROI_RULE, detector, split_for  # noqa: E402

POOL = ("EMIDEC", "MyoPS")
N_INNER = 4
INNER_OFFSET = 31
PHASES = [f"inner_{j}" for j in range(N_INNER)] + ["inner_curves", "select", "evaluate"]


def grid_values(config) -> torch.Tensor:
    """The threshold grid of ``tune_thresholds`` (float32, same arange)."""
    return torch.arange(config.eval.threshold_grid_start, config.eval.threshold_grid_stop + 1e-9,
                        config.eval.threshold_grid_step, dtype=torch.float32)


def inner_parts(records, fold: int, split_seed: int) -> list[list[str]]:
    """4 parts of the outer training patients, stratified by (dataset, ground-truth scar)."""
    rng = random.Random(split_seed * 100 + fold + INNER_OFFSET)
    parts: list[list[str]] = [[] for _ in range(N_INNER)]
    offset = 0
    for key in sorted({(r.dataset, bool(r.is_pathological)) for r in records}):
        group = sorted(r.case_id for r in records if (r.dataset, bool(r.is_pathological)) == key)
        rng.shuffle(group)
        for i, case_id in enumerate(group):
            parts[(offset + i) % N_INNER].append(case_id)
        offset += len(group)
    return [sorted(p) for p in parts]


def select_thresholds(curves: pd.DataFrame, grid: np.ndarray) -> dict:
    """``inference.tune_thresholds`` on per-patient counts (one row per patient and grid index)."""
    curves = curves.sort_values(["case_id", "t_index"])
    n_grid = len(grid)

    def dice_matrix(prefix: str, frame: pd.DataFrame) -> np.ndarray:
        inter = frame[f"{prefix}_inter"].to_numpy(np.float64).reshape(-1, n_grid)
        total = (frame[f"{prefix}_pred"].to_numpy(np.float64)
                 + frame[f"{prefix}_gt"].to_numpy(np.float64)).reshape(-1, n_grid)
        value = (2 * inter + 1e-8) / (total + 1e-8)
        return np.where(total == 0, 1.0, value)

    ids = curves.case_id.drop_duplicates().tolist()
    upper = [c.upper() for c in ids]
    pathological = np.array([c.startswith("CASE_P") for c in upper])
    normal = np.array([c.startswith("CASE_N") for c in upper])
    distance = np.abs(grid.astype(np.float64) - 0.5)
    myo = dice_matrix("myo", curves).mean(axis=0)
    best_myo = int(np.argmax(myo - 1e-9 * distance))
    scar_all = dice_matrix("scar", curves)
    scar = scar_all[pathological].mean(axis=0) if pathological.any() else np.zeros(n_grid)
    fp_all = (curves.scar_pred.to_numpy().reshape(-1, n_grid) > 0).astype(np.float64)
    fp = fp_all[normal].mean(axis=0) if normal.any() else np.zeros(n_grid)
    best_scar = int(np.argmax(scar - 1e-6 * fp - 1e-9 * distance))
    return {"myo": float(grid[best_myo]), "inner_patient_dice_myo_all": float(myo[best_myo]),
            "scar": float(grid[best_scar]), "inner_patient_dice_scar_pathological": float(scar[best_scar]),
            "inner_normal_scar_fp_case_fraction": float(fp[best_scar]),
            "n_inner_all": len(ids), "n_inner_pathological": int(pathological.sum()),
            "n_inner_normal": int(normal.sum()), "source": "nested inner CV (4 parts)"}


@torch.no_grad()
def patient_curves(record, models, geometry, device, grid: torch.Tensor) -> list[dict]:
    """Counts per grid threshold in original geometry (prediction path of ``predict_and_describe``)."""
    image, label, spacing = load_case(record, device)
    centre = locate_heart(image, spacing, models["crop"], geometry["full_extent_mm"],
                          geometry["full_size"], 0.5, geometry["percentile"], geometry["roi_rule"])
    prediction = predict_volume_physical(image, spacing, models, "fib", geometry["roi_extent_mm"],
                                         geometry["roi_size"], geometry["full_extent_mm"],
                                         geometry["full_size"], geometry["percentile"], centre,
                                         myo_mode=geometry["myo_mode"])
    gt_myo, gt_scar = decode_label(label, record.dataset)
    g = grid.to(device).reshape(-1, 1)
    out = {}
    for name, prob, truth in (("myo", prediction.myocardium, gt_myo), ("scar", prediction.scar, gt_scar)):
        p, t = prob.reshape(1, -1), truth.reshape(1, -1).bool()
        predicted = p >= g
        out[f"{name}_inter"] = (predicted & t).sum(dim=1).cpu().numpy()
        out[f"{name}_pred"] = predicted.sum(dim=1).cpu().numpy()
        out[f"{name}_gt"] = np.full(len(grid), int(t.sum()))
    return [{"dataset": record.dataset, "case_id": record.case_id, "t_index": i,
             "threshold": float(grid[i]), **{k: int(v[i]) for k, v in out.items()}}
            for i in range(len(grid))]


def train_inner(train_records, config, context, geometry, inner_dir: Path, seed: int, args, stop,
                logger, prefix: str) -> dict:
    """One inner cascade, the v4_cv recipe (MyoSegNet then ScarSegNet, coupling standard)."""
    seed_everything(seed)
    models = build_models(config.model.channels, config.model.cbam_reduction, config.model.num_classes,
                          config.model.pde_steps, config.model.crop_channels)
    cascade = {"myo": models["myo"], "scar": models["scar"]}
    cache = build_physical_cache(train_records, context.device, geometry["roi_extent_mm"],
                                 geometry["roi_size"], geometry["full_extent_mm"], geometry["full_size"],
                                 geometry["percentile"], with_full_frame=False, centre_rule=CENTRE_RULE)
    weights = class_weights_from(cache, config.model.num_classes)
    writer = AsyncWriter()
    factory = lambda stage: StageCheckpointer(inner_dir / "checkpoints", stage, stop,  # noqa: E731
                                              writer, args.checkpoint_every)
    trainer = Trainer(cascade, config, context, weights, checkpoints=factory, logger=logger,
                      log_prefix=prefix)
    trainer.set_source_sampling(cache)
    results = {"myo": trainer.train_myocardium(cache).to_dict()}
    scar_input = trainer.scar_inputs(cache)
    results["scar"] = trainer.train_scar(cache, scar_input).to_dict()
    writer.flush()
    (inner_dir / "models").mkdir(parents=True, exist_ok=True)
    for key, module in cascade.items():
        torch.save(module.state_dict(), inner_dir / "models" / f"{key}.pt")
    counts = pd.Series([r.dataset for r in train_records]).value_counts().to_dict()
    atomic_write_json({**results, "patients": counts, "seed": seed, "pad_mode": PAD_MODE,
                       "centre_rule": CENTRE_RULE}, inner_dir / "training.json")
    del cache, scar_input
    torch.cuda.empty_cache()
    return results


def load_cascade(folder: Path, config, device) -> dict:
    from cardiomri_gpu.models import scar_arch
    arch = scar_arch(folder)
    nets = build_models(config.model.channels, config.model.cbam_reduction, config.model.num_classes,
                        arch.get("pde_steps", config.model.pde_steps), config.model.crop_channels,
                        learn_pde=arch.get("learn_pde", True))
    cascade = {"myo": nets["myo"], "scar": nets["scar"]}
    for key, module in cascade.items():
        module.load_state_dict(torch.load(folder / f"{key}.pt", map_location="cpu", weights_only=True))
        module.to(device).eval()
    return cascade


def run_fold(fold, records, index, config, context, geometry, args, state, out, stop, logger):
    fold_dir = out / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    phases = state["folds"][str(fold)]
    outer_dir = Path(args.outer) / f"fold_{fold}"
    split = json.loads((outer_dir / "split.json").read_text(encoding="utf-8"))
    assert split == split_for(fold, records, args.split_seed, POOL), "outer split differs from cv_nocmr"
    pool = [index[c] for c in split["train"] + split["val"]]
    assert all(r.dataset in POOL for r in pool) and len(pool) == len(set(split["train"] + split["val"]))
    assert not set(r.case_id for r in pool) & set(split["heldout"])
    parts = inner_parts(pool, fold, args.split_seed)
    atomic_write_json({"outer_split": split, "inner_parts": parts}, fold_dir / "split.json")
    grid = grid_values(config)
    crop = detector(fold, config, context.device)

    for j in range(N_INNER):
        if phases[f"inner_{j}"]:
            continue
        held = set(parts[j])
        train_records = [r for r in pool if r.case_id not in held]
        prefix = f"[fold {fold} inner {j}] "
        logger.event(f"{prefix}training on {len(train_records)} patients", fold=fold, kind="inner_start")
        t0 = time.perf_counter()
        train_inner(train_records, config, context, geometry, fold_dir / f"inner_{j}",
                    config.seed * 1000 + 10 * fold + j, args, stop, logger, prefix)
        phases[f"inner_{j}"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}done in {time.perf_counter() - t0:.0f} s", fold=fold, kind="inner_done",
                     peak_rss_mb=peak_rss_mb())
        if stop.requested():
            raise StopRequested("stop requested after inner model")

    if not phases["inner_curves"]:
        rows = []
        for j in range(N_INNER):
            models = {**load_cascade(fold_dir / f"inner_{j}" / "models", config, context.device),
                      "crop": crop}
            for case_id in parts[j]:
                rows += [{**row, "inner": j} for row in
                         patient_curves(index[case_id], models, geometry, context.device, grid)]
        pd.DataFrame(rows).to_csv(fold_dir / "curves_inner.csv", index=False)
        phases["inner_curves"] = True
        atomic_write_json(state, out / "state.json")

    if not phases["select"]:
        tuned = select_thresholds(pd.read_csv(fold_dir / "curves_inner.csv"), grid.numpy())
        atomic_write_json(tuned, fold_dir / "thresholds.json")
        phases["select"] = True
        atomic_write_json(state, out / "state.json")
        old = json.loads((outer_dir / "thresholds.json").read_text(encoding="utf-8"))
        logger.event(f"[fold {fold}] nested thresholds myo={tuned['myo']:.3f} scar={tuned['scar']:.3f} "
                     f"(validation: {old['myo']:.3f} / {old['scar']:.3f})", fold=fold, kind="thresholds")
    thresholds = json.loads((fold_dir / "thresholds.json").read_text(encoding="utf-8"))

    if not phases["evaluate"]:
        models = {**load_cascade(outer_dir / "models", config, context.device), "crop": crop}
        heldout = [index[c] for c in split["heldout"]]
        with torch.no_grad():
            cases = [predict_and_describe(r, models, thresholds, geometry, context.device) for r in heldout]
        frame = score(cases, None)
        frame["fold"], frame["cohort"], frame["variant"] = fold, "oof", "nested"
        frame.to_csv(fold_dir / "scores.csv", index=False)
        rows = []
        for record in heldout:
            if record.dataset in POOL:
                rows += patient_curves(record, models, geometry, context.device, grid)
        pd.DataFrame(rows).to_csv(fold_dir / "curves_outer.csv", index=False)
        phases["evaluate"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"[fold {fold}] OOF Dice myo {frame.dice_myo.mean():.4f}, scar "
                     f"{frame.dice_scar.mean():.4f}", fold=fold, kind="evaluated")


def sanity(out: Path, outer: Path, config) -> dict:
    """Dice from the outer counts at the validation and at the nested thresholds vs the scored runs."""
    grid = grid_values(config).numpy()
    result = {}
    for label, folder in (("validation_vs_cv_nocmr", outer), ("nested_vs_scores", out)):
        diffs = []
        for fold in range(5):
            curves = pd.read_csv(out / f"fold_{fold}" / "curves_outer.csv")
            t = json.loads((folder / f"fold_{fold}" / "thresholds.json").read_text(encoding="utf-8"))
            scores = pd.read_csv(folder / f"fold_{fold}" / "scores.csv").set_index("case_id")
            for name in ("myo", "scar"):
                i = int(np.argmin(np.abs(grid - t[name])))
                sub = curves[curves.t_index == i].set_index("case_id")
                total = sub[f"{name}_pred"] + sub[f"{name}_gt"]
                dice = ((2 * sub[f"{name}_inter"] + 1e-8) / (total + 1e-8)).where(total > 0, 1.0)
                diffs.append(np.abs(dice - scores.loc[sub.index, f"dice_{name}"]).to_numpy())
        result[label] = float(np.concatenate(diffs).max())
    return result


def print_status(out: Path) -> None:
    path = out / "state.json"
    if not path.exists():
        print(f"no run at {out}")
        return
    state = json.loads(path.read_text(encoding="utf-8"))
    for fold, phases in state["folds"].items():
        print(f"fold {fold}: " + "  ".join(f"{p}:{'done' if v else '-'}" for p, v in phases.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--outer", default=None, help="outer CV run (default outputs/v4/cv_nocmr_s<seed>)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--folds", default=None)
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if args.status:
        print_status(out)
        return
    if args.train_seed is None:
        raise SystemExit("--train-seed is required")
    out.mkdir(parents=True, exist_ok=True)
    set_pad_mode(PAD_MODE)
    set_coupling("standard")
    config = load_config(ROOT / args.config)
    args.split_seed = int(config.seed)
    config.seed = int(args.train_seed)
    config.train.train_controls = False
    config.train.hnm_gamma = 0.0
    args.outer = str(Path(args.outer) if args.outer else ROOT / f"outputs/v4/cv_nocmr_s{config.seed}")
    outer_identity = json.loads((Path(args.outer) / "identity.json").read_text(encoding="utf-8"))
    assert outer_identity["train_seed"] == config.seed and outer_identity.get("train_pool") == list(POOL)
    assert "coupling" not in outer_identity and "reuse_from" not in outer_identity
    identity = {"config": args.config, "train_seed": config.seed, "split_seed": args.split_seed,
                "outer": args.outer, "pool": list(POOL), "n_inner": N_INNER,
                "inner_split_seed": f"split_seed*100 + fold + {INNER_OFFSET}",
                "inner_train_seed": "train_seed*1000 + 10*fold + j", "pad_mode": PAD_MODE,
                "centre_rule": CENTRE_RULE, "roi_rule": ROI_RULE, "coupling": "standard",
                "epochs": [config.train.epochs_myo, config.train.epochs_scar]}
    identity_path = out / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise SystemExit(f"{out} was created with different settings")
    else:
        atomic_write_json(identity, identity_path)

    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    context = RunContext.create(args.device, config.seed, config.precision, config.strict_determinism)
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": ROI_RULE, "myo_mode": "myosegnet"}
    records = manifest_records(MANIFEST, roles=("cv",), datasets=LGE)
    index = {r.case_id: r for r in records}
    state_path = out / "state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else
             {"folds": {str(k): {p: False for p in PHASES} for k in range(5)},
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    atomic_write_json(state, state_path)
    selected = [int(f) for f in args.folds.split(",")] if args.folds else list(range(5))
    started = time.perf_counter()
    try:
        for fold in selected:
            if all(state["folds"][str(fold)].values()):
                continue
            t0 = time.perf_counter()
            run_fold(fold, records, index, config, context, geometry, args, state, out, stop, logger)
            logger.event(f"[fold {fold}] done in {time.perf_counter() - t0:.0f} s", fold=fold,
                         kind="fold_done", peak_rss_mb=peak_rss_mb())
            if stop.requested():
                raise StopRequested("stop requested after fold")
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}); resume with the same command", kind="stopped")
        stop.uninstall()
        logger.close()
        return
    if all(all(p.values()) for p in state["folds"].values()):
        frames = [pd.read_csv(out / f"fold_{k}" / "scores.csv") for k in range(5)]
        pd.concat(frames, ignore_index=True).to_csv(out / "oof_scores.csv", index=False)
        check = sanity(out, Path(args.outer), config)
        atomic_write_json(check, out / "sanity.json")
        logger.event(f"sanity (max |Dice from counts - scored|): {check}", kind="sanity")
    logger.event(f"finished in {time.perf_counter() - started:.0f} s this session", kind="done")
    stop.uninstall()
    logger.close()


if __name__ == "__main__":
    main()
