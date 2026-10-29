"""Five-fold cross-validation of the joint model -- interruptible and resumable.

What is cross-validated
-----------------------
* **MyoPS, all 25 patients** -> 5 folds of 5.  Every MyoPS patient receives an
  out-of-fold prediction, so the MyoPS estimate rests on 25 patients instead
  of 8.
* **EMIDEC, the 80 non-test patients** (the canonical train+val) -> 5 folds of
  16, stratified normal/pathological.  Every one of the 26 normal patients gets
  an out-of-fold prediction -- the independent set on which the scar-presence
  rule of REPORT §10.4 can finally be checked, because none of those patients
  was used to train the model that scores them *or* to derive the rule.
* **EMIDEC test (20)** stays fixed and is scored by every fold model, which keeps
  it comparable with every earlier run and gives its fold-to-fold spread.

Within a fold, the four remaining folds are split into train and an inner
validation set (EMIDEC 8 stratified + MyoPS 3).  Thresholds are tuned on the
inner validation set only; the post-processing rule is derived from train+inner
validation only; the held-out fold is touched once, for scoring.

The three control networks are *not* trained here: their comparison with the
cascade was made on the fixed split (REPORT §10.3) and neither goal of this run
needs them.  That halves the cost of a fold.

Stopping and resuming
---------------------
Stop at any moment with Ctrl+C, or by creating the file ``<out>/STOP``.  The
current epoch finishes, a snapshot is written, the process exits.  Resume by
running **the same command** again.  Finished folds and phases are skipped,
an unfinished training stage continues from its last snapshot (at most
``--checkpoint-every`` seconds of work are repeated).  ``--status`` prints
progress without running anything.

    python scripts/cv_joint.py --out outputs/cv --device cuda
    python scripts/cv_joint.py --out outputs/cv --status

Re-scoring trained folds with another ROI rule
----------------------------------------------
``--reuse-models DIR`` takes the fold networks (and the fold assignment) of an
earlier run instead of training; only thresholds -> rule -> evaluate run again.
``--roi-rule`` picks how the ROI centre is taken from CropNet (REPORT §10.7);
``outputs/cv`` itself was made with ``peak``.

    python scripts/cv_joint.py --out outputs/cv_freq --reuse-models outputs/cv --roi-rule freq
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.checkpoint import (AsyncWriter, StageCheckpointer, StopController,
                                      StopRequested, atomic_write_json)
from cardiomri_gpu.config import load_config
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from, emidec_records,
                                    myops_records)
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.engine import Trainer
from cardiomri_gpu.inference import (DEFAULT_ROI_RULE, tune_thresholds,
                                     validation_probabilities_physical)
from cardiomri_gpu.models import build_models
from cardiomri_gpu.postprocess import margin_rule, predict_and_describe, score
from cardiomri_gpu.resources import peak_rss_mb
from cardiomri_gpu.runlog import RunLogger
from cardiomri_gpu.stats import bootstrap_ci

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
PHASES = ("train", "thresholds", "rule", "evaluate")


# --------------------------------------------------------------------------- #
# folds
# --------------------------------------------------------------------------- #

def make_folds(emidec, myops, n_folds: int, seed: int) -> dict:
    """Deterministic, stratified fold assignment; written once, reused on resume."""
    rng = random.Random(seed)
    non_test = [r for r in emidec if r.split in ("train", "val")]
    normals = sorted(r.case_id for r in non_test if not r.is_pathological)
    pathological = sorted(r.case_id for r in non_test if r.is_pathological)
    myops_ids = sorted(r.case_id for r in myops)
    for group in (normals, pathological, myops_ids):
        rng.shuffle(group)
    folds: list[dict] = [{"emidec": [], "myops": []} for _ in range(n_folds)]
    # deal each stratum round-robin so every fold has normals and pathological
    for index, case_id in enumerate(normals + pathological):
        folds[index % n_folds]["emidec"].append(case_id)
    for index, case_id in enumerate(myops_ids):
        folds[index % n_folds]["myops"].append(case_id)
    return {"n_folds": n_folds, "seed": seed, "folds": folds,
            "emidec_test": sorted(r.case_id for r in emidec if r.split == "test")}


def fold_split(assignment: dict, fold: int, seed: int, inner_emidec: int = 8,
               inner_myops: int = 3) -> dict:
    """Held-out = fold ``k``; the rest -> train + stratified inner validation."""
    folds = assignment["folds"]
    held = folds[fold]
    rest_emidec = [c for k, f in enumerate(folds) if k != fold for c in f["emidec"]]
    rest_myops = [c for k, f in enumerate(folds) if k != fold for c in f["myops"]]
    rng = random.Random(seed * 100 + fold)
    rest_normals = sorted(c for c in rest_emidec if c.startswith("Case_N"))
    rest_path = sorted(c for c in rest_emidec if c.startswith("Case_P"))
    rng.shuffle(rest_normals)
    rng.shuffle(rest_path)
    n_normals = round(inner_emidec * len(rest_normals) / max(len(rest_emidec), 1))
    inner = rest_normals[:n_normals] + rest_path[:inner_emidec - n_normals]
    myops_sorted = sorted(rest_myops)
    rng.shuffle(myops_sorted)
    inner_myops_ids = myops_sorted[:inner_myops]
    return {
        "heldout_emidec": held["emidec"], "heldout_myops": held["myops"],
        "val_emidec": inner, "val_myops": inner_myops_ids,
        "train_emidec": [c for c in rest_emidec if c not in inner],
        "train_myops": [c for c in rest_myops if c not in inner_myops_ids],
    }


def subsample_training(split: dict, fraction: float, seed: int, fold: int) -> dict:
    """Stratified, nested subsample of a fold's training patients (learning curve).

    Normals and pathological EMIDEC patients and MyoPS patients are shuffled once
    with a fixed per-fold seed and the first ``round(fraction * n)`` of each stratum
    are kept, so a smaller fraction is always a subset of a larger one.  Validation
    and held-out patients are untouched.
    """
    if fraction >= 1.0:
        return split
    rng = random.Random(seed * 1000 + fold)
    kept = {}
    for key in ("train_emidec", "train_myops"):
        strata = ([sorted(c for c in split[key] if c.startswith("Case_N")),
                   sorted(c for c in split[key] if c.startswith("Case_P"))]
                  if key == "train_emidec" else [sorted(split[key])])
        chosen = []
        for stratum in strata:
            order = stratum[:]
            rng.shuffle(order)
            chosen += order[:max(1, round(fraction * len(order)))]
        kept[key] = [c for c in split[key] if c in set(chosen)]
    return {**split, **kept, "train_fraction": fraction}


# --------------------------------------------------------------------------- #
# state
# --------------------------------------------------------------------------- #

def load_state(path: Path, n_folds: int) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"folds": {str(k): {phase: False for phase in PHASES} for k in range(n_folds)},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}


def print_status(out: Path) -> None:
    state_path = out / "state.json"
    if not state_path.exists():
        print(f"no run at {out}")
        return
    state = json.loads(state_path.read_text(encoding="utf-8"))
    print(f"run: {out}   started {state.get('started')}")
    for fold, phases in state["folds"].items():
        marks = "  ".join(f"{p}:{'done' if phases[p] else '-'}" for p in PHASES)
        line = f"  fold {fold}: {marks}"
        checkpoints = out / f"fold_{fold}" / "checkpoints"
        if checkpoints.exists() and not phases["train"]:
            finals = sorted(p.name.split(".")[0] for p in checkpoints.glob("*.final.pt"))
            partial = sorted(p.name.split(".")[0] for p in checkpoints.glob("*.progress.pt"))
            line += f"   [stages done: {finals or '-'}; in progress: {partial or '-'}]"
        print(line)
    if (out / "STOP").exists():
        print("  STOP file present -- the run will stop at the next epoch boundary")


# --------------------------------------------------------------------------- #
# per-fold phases
# --------------------------------------------------------------------------- #

def records_by_id(emidec, myops) -> dict:
    return {r.case_id: r for r in list(emidec) + list(myops)}


def run_fold(fold: int, split: dict, config, context, geometry, args, index, state, out: Path,
             stop: StopController, logger: RunLogger) -> None:
    fold_dir = out / f"fold_{fold}"
    phases = state["folds"][str(fold)]
    records = lambda ids: [index[c] for c in ids]  # noqa: E731
    prefix = f"[fold {fold}] "

    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels)

    # ---------------- train (or take the networks of an earlier run)
    if not phases["train"] and args.reuse_models and not args.retrain:
        source = Path(args.reuse_models) / f"fold_{fold}"
        (fold_dir / "models").mkdir(parents=True, exist_ok=True)
        for path in (source / "models").glob("*.pt"):
            shutil.copy2(path, fold_dir / "models" / path.name)
        shutil.copy2(source / "training.json", fold_dir / "training.json")
        phases["train"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}networks taken from {source}", fold=fold, kind="reuse")
    if not phases["train"] and args.retrain in ("scar", "myo_scar"):
        # the earlier run's CropNet (and MyoSegNet, for "scar"); the rest trained again
        source = Path(args.reuse_models) / f"fold_{fold}"
        (fold_dir / "models").mkdir(parents=True, exist_ok=True)
        for key in (("crop", "myo") if args.retrain == "scar" else ("crop",)):
            shutil.copy2(source / "models" / f"{key}.pt", fold_dir / "models" / f"{key}.pt")
            models[key].load_state_dict(torch.load(source / "models" / f"{key}.pt",
                                                   map_location="cpu", weights_only=True))
        train_records = records(split["train_emidec"] + split["train_myops"])
        logger.event(f"{prefix}retrain {args.retrain} on {len(train_records)} patients; "
                     f"rest from {source}; fp_penalty={config.loss.fp_penalty} "
                     f"({config.loss.fp_scope}); hnm_gamma={config.train.hnm_gamma}; "
                     f"myo_scar_weight={config.train.myo_scar_weight}",
                     fold=fold, kind="fold_start")
        cache = build_physical_cache(train_records, context.device, geometry["roi_extent_mm"],
                                     geometry["roi_size"], geometry["full_extent_mm"],
                                     geometry["full_size"], geometry["percentile"],
                                     split_no_reflow=args.split_no_reflow)
        weights = class_weights_from(cache, config.model.num_classes)
        writer = AsyncWriter()
        factory = lambda stage: StageCheckpointer(fold_dir / "checkpoints", stage, stop,  # noqa: E731
                                                  writer, args.checkpoint_every)
        trainer = Trainer({"myo": models["myo"], "scar": models["scar"]}, config, context,
                          weights, checkpoints=factory, logger=logger, log_prefix=prefix)
        stage_results = {}
        if args.retrain == "myo_scar":
            stage_results["myo"] = trainer.train_myocardium(cache).to_dict()
            torch.save(models["myo"].state_dict(), fold_dir / "models" / "myo.pt")
        scar_input = trainer.scar_inputs(cache)
        stage_results["scar"] = trainer.train_scar(cache, scar_input).to_dict()
        writer.flush()
        torch.save(models["scar"].state_dict(), fold_dir / "models" / "scar.pt")
        atomic_write_json({**stage_results, "reused_from": str(source)},
                          fold_dir / "training.json")
        del cache, scar_input
        if context.device.type == "cuda":
            torch.cuda.empty_cache()
        phases["train"] = True
        atomic_write_json(state, out / "state.json")
    if not phases["train"]:
        train_records = records(split["train_emidec"] + split["train_myops"])
        logger.event(f"{prefix}training on {len(train_records)} patients "
                     f"(EMIDEC {len(split['train_emidec'])}, MyoPS {len(split['train_myops'])})",
                     fold=fold, kind="fold_start")
        cache = build_physical_cache(train_records, context.device, geometry["roi_extent_mm"],
                                     geometry["roi_size"], geometry["full_extent_mm"],
                                     geometry["full_size"], geometry["percentile"],
                                     split_no_reflow=args.split_no_reflow)
        weights = class_weights_from(cache, config.model.num_classes)
        writer = AsyncWriter()
        factory = lambda stage: StageCheckpointer(fold_dir / "checkpoints", stage, stop,  # noqa: E731
                                                  writer, args.checkpoint_every)
        trainer = Trainer(models, config, context, weights, checkpoints=factory,
                          logger=logger, log_prefix=prefix)
        results = trainer.fit(cache)
        writer.flush()
        (fold_dir / "models").mkdir(parents=True, exist_ok=True)
        for key, module in models.items():
            torch.save(module.state_dict(), fold_dir / "models" / f"{key}.pt")
        atomic_write_json({k: v.to_dict() for k, v in results.items()},
                          fold_dir / "training.json")
        del cache
        if context.device.type == "cuda":
            torch.cuda.empty_cache()
        phases["train"] = True
        atomic_write_json(state, out / "state.json")
    else:
        for key, module in models.items():
            path = fold_dir / "models" / f"{key}.pt"
            if path.exists():
                module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    for module in models.values():
        module.to(context.device).eval()
    if stop.requested():
        raise StopRequested("stop requested between phases")

    # ---------------- thresholds (inner validation only)
    thresholds_path = fold_dir / "thresholds.json"
    if not phases["thresholds"]:
        probabilities, target, case_index, case_ids = validation_probabilities_physical(
            records(split["val_emidec"] + split["val_myops"]), models, {"FibroSegNet": "fib"},
            context.device, geometry["roi_extent_mm"], geometry["roi_size"],
            geometry["full_extent_mm"], geometry["full_size"], geometry["percentile"],
            roi_rule=geometry["roi_rule"], myo_mode=geometry["myo_mode"])
        tuned = tune_thresholds(probabilities, target, case_index, case_ids,
                                config.eval.threshold_grid_start, config.eval.threshold_grid_stop,
                                config.eval.threshold_grid_step)["FibroSegNet"]
        atomic_write_json(tuned, thresholds_path)
        phases["thresholds"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}thresholds myo={tuned['myo']:.3f} scar={tuned['scar']:.3f}",
                     fold=fold, kind="thresholds", **{k: tuned[k] for k in ("myo", "scar")})
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))

    # ---------------- post-processing rule (train + inner validation only)
    rule_path = fold_dir / "rule.json"
    if not phases["rule"]:
        allowed = records(split["train_emidec"] + split["train_myops"]
                          + split["val_emidec"] + split["val_myops"])
        cases = [predict_and_describe(r, models, thresholds, geometry, context.device)
                 for r in allowed]
        rule, evidence = margin_rule(cases)
        atomic_write_json({"rule": rule, "evidence": evidence}, rule_path)
        phases["rule"] = True
        atomic_write_json(state, out / "state.json")
        logger.event(f"{prefix}rule {rule}", fold=fold, kind="rule", **rule)
    rule = json.loads(rule_path.read_text(encoding="utf-8"))["rule"]

    # ---------------- evaluate: held-out fold (OOF) and the fixed EMIDEC test
    if not phases["evaluate"]:
        frames = []
        for cohort, ids in (("oof", split["heldout_emidec"] + split["heldout_myops"]),
                            ("emidec_test", index["__emidec_test__"])):
            cases = [predict_and_describe(r, models, thresholds, geometry, context.device)
                     for r in records(ids)]
            for variant, applied in (("raw", None), ("postprocessed", rule)):
                frame = score(cases, applied)
                frame["cohort"], frame["variant"], frame["fold"] = cohort, variant, fold
                frames.append(frame)
        result = pd.concat(frames, ignore_index=True)
        temporary = fold_dir / "scores.csv.tmp"
        result.to_csv(temporary, index=False)
        temporary.replace(fold_dir / "scores.csv")
        phases["evaluate"] = True
        atomic_write_json(state, out / "state.json")
        oof = result[(result.cohort == "oof") & (result.variant == "postprocessed")]
        logger.event(f"{prefix}evaluated: OOF Dice myo {oof.dice_myo.mean():.4f}, "
                     f"scar {oof.dice_scar.mean():.4f}", fold=fold, kind="evaluated")


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #

def aggregate(out: Path, n_folds: int, device: torch.device, samples: int, seed: int) -> dict:
    frames = [pd.read_csv(out / f"fold_{k}" / "scores.csv") for k in range(n_folds)
              if (out / f"fold_{k}" / "scores.csv").exists()]
    if len(frames) < n_folds:
        return {"complete": False, "folds_scored": len(frames)}
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(out / "summary" / "all_scores.csv", index=False)
    summary: dict = {"complete": True}

    def ci(values) -> list:
        mean, low, high = bootstrap_ci(list(values), samples, seed, device)
        return [round(mean, 4), round(low, 4), round(high, 4)]

    for variant in ("raw", "postprocessed"):
        oof = scores[(scores.cohort == "oof") & (scores.variant == variant)]
        block = {}
        for dataset in ("EMIDEC", "MyoPS"):
            sub = oof[oof.dataset == dataset]
            pathological = sub[sub.case_group == "pathological"]
            normal = sub[sub.case_group == "normal"]
            block[dataset] = {
                "n": int(len(sub)),
                "dice_myo": ci(sub.dice_myo), "dice_scar_all": ci(sub.dice_scar),
                "dice_scar_pathological": ci(pathological.dice_scar),
                "hd95_myo": ci(sub.hd95_myo), "hd95_scar_pathological": ci(pathological.hd95_scar),
                "avd_myo": ci(sub.avd_myo), "avd_scar_pathological": ci(pathological.avd_scar),
                "missed_pathological": int((~pathological.scar_pred_nonempty).sum()),
            }
            if len(normal):
                block[dataset]["fp_normals"] = f"{int(normal.scar_pred_nonempty.sum())}/{len(normal)}"
        summary[f"oof_{variant}"] = block

        test = scores[(scores.cohort == "emidec_test") & (scores.variant == variant)]
        per_fold = test.groupby("fold").agg(dice_myo=("dice_myo", "mean"),
                                            dice_scar=("dice_scar", "mean"),
                                            hd95_myo=("hd95_myo", "mean"))
        normal = test[test.case_group == "normal"]
        summary[f"emidec_test_{variant}"] = {
            "per_fold_mean": per_fold.round(4).to_dict("index"),
            "dice_myo_mean_sd": [round(per_fold.dice_myo.mean(), 4), round(per_fold.dice_myo.std(), 4)],
            "dice_scar_mean_sd": [round(per_fold.dice_scar.mean(), 4), round(per_fold.dice_scar.std(), 4)],
            "hd95_myo_mean_sd": [round(per_fold.hd95_myo.mean(), 4), round(per_fold.hd95_myo.std(), 4)],
            "fp_normals_per_fold": normal.groupby("fold").scar_pred_nonempty.sum().astype(int).tolist(),
        }
    atomic_write_json(summary, out / "summary" / "cv_summary.json")
    return summary


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--out", default="outputs/cv")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default=None, help="subset, e.g. 0,1 (default: all)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-no-reflow", action="store_true")
    parser.add_argument("--checkpoint-every", type=float, default=120.0,
                        help="seconds between in-stage snapshots (bounded lost work)")
    parser.add_argument("--roi-extent-mm", type=float, default=140.0)
    parser.add_argument("--full-extent-mm", type=float, default=360.0)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--roi-rule", default=DEFAULT_ROI_RULE, choices=("freq", "peak"),
                        help="ROI-centre rule (REPORT §10.7); outputs/cv was made with 'peak'")
    parser.add_argument("--reuse-models", default=None,
                        help="CV directory whose fold networks are reused (no training)")
    parser.add_argument("--retrain", default=None, choices=("scar", "myo_scar"),
                        help="with --reuse-models: train ScarSegNet (or MyoSegNet + ScarSegNet) "
                             "again, reuse the rest")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="learning curve: stratified nested share of each fold's training "
                             "patients (validation and held-out unchanged)")
    parser.add_argument("--myo-scar-weight", type=float, default=1.0,
                        help="MyoSegNet CE weight of scar pixels (losses.py)")
    parser.add_argument("--myo-mode", default="myosegnet", choices=("myosegnet", "refine"),
                        help="myocardium fed to ScarSegNet at inference (inference.scar_pass)")
    parser.add_argument("--fp-penalty", type=float, default=0.0,
                        help="weight of the slice-level false-scar penalty (losses.py)")
    parser.add_argument("--fp-topk", type=int, default=32)
    parser.add_argument("--hnm-gamma", type=float, default=0.0,
                        help="online hard negative mining weight for ScarSegNet (engine.py)")
    parser.add_argument("--fp-scope", default="scar_free_slices",
                        choices=("scar_free_slices", "normal_patients"),
                        help="penalise all scar-free slices, or only slices of normal patients")
    parser.add_argument("--train-seed", type=int, default=None,
                        help="seed of weight initialisation, batch order and augmentation "
                             "(default: the config seed); folds and the inner validation split "
                             "always use the config seed")
    parser.add_argument("--source-sampling", default="permutation",
                        choices=("permutation", "natural", "balanced"),
                        help="how slices of EMIDEC and MyoPS are drawn (engine.set_source_sampling)")
    parser.add_argument("--status", action="store_true", help="print progress and exit")
    args = parser.parse_args()

    out = Path(args.out)
    if args.status:
        print_status(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary").mkdir(exist_ok=True)

    config = load_config(args.config)
    # folds, inner validation and bootstrap keep the config seed; --train-seed changes only
    # initialisation, batch order and augmentation draws
    split_seed = int(config.seed)
    if args.train_seed is not None:
        config.seed = int(args.train_seed)
    config.train.source_sampling = args.source_sampling
    config.train.train_controls = False
    config.loss.fp_penalty = args.fp_penalty
    config.loss.fp_topk = args.fp_topk
    config.loss.fp_scope = args.fp_scope
    config.train.hnm_gamma = args.hnm_gamma
    config.train.myo_scar_weight = args.myo_scar_weight
    if args.retrain and not args.reuse_models:
        raise SystemExit("--retrain needs --reuse-models")
    if args.split_no_reflow:
        config.model.num_classes = 4

    # the run's identity: refuse to resume a directory made with different settings
    identity = {"config": args.config, "split_no_reflow": args.split_no_reflow,
                "n_folds": args.n_folds, "seed": config.seed,
                "roi_extent_mm": args.roi_extent_mm, "full_extent_mm": args.full_extent_mm,
                "epochs": [config.train.epochs_crop, config.train.epochs_myo,
                           config.train.epochs_scar],
                "roi_rule": args.roi_rule, "reuse_models": args.reuse_models,
                "retrain": args.retrain, "fp_penalty": args.fp_penalty,
                "fp_topk": args.fp_topk, "fp_scope": args.fp_scope,
                "hnm_gamma": args.hnm_gamma, "myo_scar_weight": args.myo_scar_weight,
                "myo_mode": args.myo_mode, "train_fraction": args.train_fraction,
                "train_seed": args.train_seed, "source_sampling": args.source_sampling}
    identity_path = out / "identity.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text(encoding="utf-8"))
        # directories made before these options existed: 'peak', trained in place
        previous.setdefault("roi_rule", "peak")
        previous.setdefault("reuse_models", None)
        previous.setdefault("retrain", None)
        previous.setdefault("fp_penalty", 0.0)
        previous.setdefault("fp_topk", 32)
        previous.setdefault("fp_scope", "scar_free_slices")
        previous.setdefault("hnm_gamma", 0.0)
        previous.setdefault("myo_scar_weight", 1.0)
        previous.setdefault("myo_mode", "myosegnet")
        previous.setdefault("train_fraction", 1.0)
        previous.setdefault("train_seed", None)
        previous.setdefault("source_sampling", "permutation")
        if previous != identity:
            raise SystemExit(f"{out} was created with different settings:\n  {previous}\n"
                             f"now:\n  {identity}\nuse another --out or delete the directory")
    else:
        atomic_write_json(identity, identity_path)

    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    geometry = {"roi_extent_mm": args.roi_extent_mm, "roi_size": config.data.roi_size,
                "full_extent_mm": args.full_extent_mm, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": args.roi_rule, "myo_mode": args.myo_mode}

    emidec = emidec_records(EMIDEC_ROOT, config.data.split_manifest)
    myops = myops_records(MYOPS_ROOT)
    folds_path = out / "folds.json"
    if not folds_path.exists() and args.reuse_models:
        shutil.copy2(Path(args.reuse_models) / "folds.json", folds_path)
    if folds_path.exists():
        assignment = json.loads(folds_path.read_text(encoding="utf-8"))
    else:
        assignment = make_folds(emidec, myops, args.n_folds, split_seed)
        atomic_write_json(assignment, folds_path)
    index = records_by_id(emidec, myops)
    index["__emidec_test__"] = assignment["emidec_test"]

    state_path = out / "state.json"
    state = load_state(state_path, args.n_folds)
    atomic_write_json(state, state_path)
    selected = ([int(x) for x in args.folds.split(",")] if args.folds
                else list(range(args.n_folds)))
    logger.event(f"CV start: folds {selected}, device {context.info.name}, "
                 f"no-reflow class {args.split_no_reflow}", kind="cv_start")

    started = time.perf_counter()
    try:
        for fold in range(args.n_folds):
            if fold not in selected or all(state["folds"][str(fold)].values()):
                # Initial weights of fold k are the (k+1)-th draw of build_models from the
                # global generator seeded once per process (verified for outputs/cv:
                # scripts/review_provenance.py).  A skipped fold still takes its draw, so a
                # resumed or partial run starts every fold from the same weights as an
                # uninterrupted one.
                build_models(config.model.channels, config.model.cbam_reduction,
                             config.model.num_classes, config.model.pde_steps,
                             config.model.crop_channels)
                if fold in selected:
                    logger.event(f"[fold {fold}] complete, skipped", fold=fold, kind="fold_skip")
                continue
            split = subsample_training(fold_split(assignment, fold, split_seed),
                                       args.train_fraction, split_seed, fold)
            atomic_write_json(split, out / f"fold_{fold}" / "split.json")
            fold_start = time.perf_counter()
            run_fold(fold, split, config, context, geometry, args, index, state, out, stop, logger)
            logger.event(f"[fold {fold}] done in {time.perf_counter() - fold_start:.0f} s",
                         fold=fold, kind="fold_done", seconds=time.perf_counter() - fold_start,
                         peak_rss_mb=peak_rss_mb())
            if stop.requested():
                raise StopRequested("stop requested after fold")
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}). Resume with the same command.",
                     kind="stopped")
        stop.uninstall()
        logger.close()
        return

    summary = aggregate(out, args.n_folds, context.device, args.bootstrap, split_seed)
    logger.event(f"CV finished in {time.perf_counter() - started:.0f} s this session; "
                 f"aggregate complete={summary.get('complete')}", kind="cv_done")
    if summary.get("complete"):
        print(json.dumps(summary, indent=2, ensure_ascii=False)[:6000])
    stop.uninstall()
    logger.close()


if __name__ == "__main__":
    main()
