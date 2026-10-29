"""Control U-Nets in the same 5-fold CV as the cascade -- train, describe, compare.

Pre-registration: JOURNAL.md, "2026-10-11 (эталоны: контроли в CV — предрегистрация)".

    python scripts/cv_controls.py train              # GPU ~35 min, interruptible / resumable
    python scripts/cv_controls.py status
    python scripts/cv_controls.py features           # GPU ~10 min: v1 and the three controls
    python scripts/cv_controls.py evaluate           # CPU: classifier, paired bootstrap, summary

What is compared
----------------
* **v1** -- the fold cascades of ``outputs/cv_freq`` (CropNet -> MyoSegNet -> ScarSegNet);
* **b2** U-Net 2D, **ba** attention U-Net 2D (CBAM), **b25** U-Net 2.5D (3 slices) --
  ``Trainer.train_controls`` (Dice + weighted CE, ``epochs_baseline`` epochs), trained here
  on exactly the training patients of each fold (``split.json`` of ``outputs/cv_freq``).

Everything else is shared with v1: the fold's own CropNet + ``freq`` decides the ROI of
out-of-fold patients, the five fold CropNets decide the EMIDEC-test ROI, each control's
thresholds are tuned on the fold's inner validation set, EMIDEC test is scored by every fold
model and by the five-fold ensemble (mean probabilities, mean thresholds).

``outputs/cv_freq/fold_k/models/{b2,ba,b25}.pt`` are UNTRAINED initial weights (cv_joint.py
saves every network, controls were switched off there) and are never read.  Nothing in
``outputs/cv`` or ``outputs/cv_freq`` is written.

Stopping: Ctrl+C or the file ``<out>/STOP``; the same command resumes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.checkpoint import (AsyncWriter, StageCheckpointer, StopController,  # noqa: E402
                                      StopRequested, atomic_write_json)
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from,  # noqa: E402
                                    emidec_records, myops_records)
from cardiomri_gpu.determinism import RunContext  # noqa: E402
from cardiomri_gpu.engine import Trainer  # noqa: E402
from cardiomri_gpu.inference import (predict_controls, tune_thresholds,  # noqa: E402
                                     validation_probabilities_physical)
from cardiomri_gpu.metrics import hd95  # noqa: E402
from cardiomri_gpu.models import build_models  # noqa: E402
from cardiomri_gpu.runlog import RunLogger  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
CONTROLS = {"b2": "UNet2D", "ba": "AttentionUNet2D", "b25": "UNet2p5D"}
MODELS = ("v1",) + tuple(CONTROLS)
PHASES = ("train", "thresholds")
BOOTSTRAP, SEED = 10_000, 2026
N_COMPARISONS = 6     # 3 controls x 2 primary end points (Bonferroni)
VERSIONS = {"b2": "ctrl_unet2d", "ba": "ctrl_attention2d", "b25": "ctrl_unet25d"}


# --------------------------------------------------------------------------- #
# common
# --------------------------------------------------------------------------- #

def setup(args):
    config = load_config(args.config)
    config.train.train_controls = True
    # --train-seed: initialisation, batch order and augmentation; folds come from --source
    if getattr(args, "train_seed", None) is not None:
        config.seed = int(args.train_seed)
    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    source = Path(args.source)
    identity = json.loads((source / "identity.json").read_text(encoding="utf-8"))
    geometry = {"roi_extent_mm": identity["roi_extent_mm"], "roi_size": config.data.roi_size,
                "full_extent_mm": identity["full_extent_mm"], "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": identity.get("roi_rule", "freq"), "myo_mode": "myosegnet"}
    if geometry["roi_rule"] != "freq":
        raise SystemExit(f"{source} was not made with the freq rule")
    index = {r.case_id: r for r in emidec_records(EMIDEC_ROOT, config.data.split_manifest)
             + myops_records(MYOPS_ROOT)}
    return config, context, source, geometry, index


def fresh_models(config) -> dict:
    return build_models(config.model.channels, config.model.cbam_reduction,
                        config.model.num_classes, config.model.pde_steps,
                        config.model.crop_channels)


def load_net(module, path: Path, device):
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return module.to(device).eval()


# --------------------------------------------------------------------------- #
# train: controls per fold + thresholds on the inner validation set
# --------------------------------------------------------------------------- #

def active_controls(args) -> list[str]:
    chosen = [k for k in (getattr(args, "controls", None) or ",".join(CONTROLS)).split(",") if k]
    unknown = sorted(set(chosen) - set(CONTROLS))
    if unknown:
        raise SystemExit(f"unknown controls {unknown}; expected a subset of {list(CONTROLS)}")
    return [k for k in CONTROLS if k in chosen]


def command_train(args) -> None:
    config, context, source, geometry, index = setup(args)
    active = active_controls(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    identity = {"source": str(source), "config": args.config, "seed": config.seed,
                "epochs_baseline": config.train.epochs_baseline,
                "batch_size_baseline": config.train.batch_size_baseline,
                "lr_baseline": config.train.lr_baseline, "roi_rule": geometry["roi_rule"],
                "roi_extent_mm": geometry["roi_extent_mm"],
                "full_extent_mm": geometry["full_extent_mm"]}
    # recorded only when not default, so directories made before these options still resume
    if active != list(CONTROLS):
        identity["controls"] = active
    if getattr(args, "train_seed", None) is not None:
        identity["train_seed"] = int(args.train_seed)
    identity_path = out / "identity.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text(encoding="utf-8"))
        if previous != identity:
            raise SystemExit(f"{out} was created with different settings:\n  {previous}\n"
                             f"now:\n  {identity}")
    else:
        atomic_write_json(identity, identity_path)
    if not (out / "folds.json").exists():
        shutil.copy2(source / "folds.json", out / "folds.json")
    assignment = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    state_path = out / "state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else
             {"folds": {str(k): {p: False for p in PHASES}
                        for k in range(assignment["n_folds"])},
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    atomic_write_json(state, state_path)
    logger = RunLogger(out)
    stop = StopController(out / "STOP").install()
    records = lambda ids: [index[c] for c in ids]  # noqa: E731
    selected = ([int(x) for x in args.folds.split(",")] if args.folds
                else list(range(assignment["n_folds"])))
    logger.event(f"controls CV start: folds {selected}, source {source}", kind="cv_start")
    started = time.perf_counter()
    try:
        for fold in selected:
            phases = state["folds"][str(fold)]
            fold_dir = out / f"fold_{fold}"
            (fold_dir / "models").mkdir(parents=True, exist_ok=True)
            if not (fold_dir / "split.json").exists():
                shutil.copy2(source / f"fold_{fold}" / "split.json", fold_dir / "split.json")
            split = json.loads((fold_dir / "split.json").read_text(encoding="utf-8"))
            nets = fresh_models(config)
            controls = {key: nets[key] for key in active}
            prefix = f"[fold {fold}] "
            fold_start = time.perf_counter()
            if not phases["train"]:
                train_records = records(split["train_emidec"] + split["train_myops"])
                logger.event(f"{prefix}training controls on {len(train_records)} patients",
                             fold=fold, kind="fold_start")
                cache = build_physical_cache(train_records, context.device,
                                             geometry["roi_extent_mm"], geometry["roi_size"],
                                             geometry["full_extent_mm"], geometry["full_size"],
                                             geometry["percentile"])
                weights = class_weights_from(cache, config.model.num_classes)
                writer = AsyncWriter()
                factory = lambda stage: StageCheckpointer(  # noqa: E731
                    fold_dir / "checkpoints", stage, stop, writer, args.checkpoint_every)
                trainer = Trainer(controls, config, context, weights, checkpoints=factory,
                                  logger=logger, log_prefix=prefix)
                results = trainer.train_controls(cache)
                writer.flush()
                for key, module in controls.items():
                    torch.save(module.state_dict(), fold_dir / "models" / f"{key}.pt")
                atomic_write_json({k: v.to_dict() for k, v in results.items()},
                                  fold_dir / "training.json")
                del cache
                if context.device.type == "cuda":
                    torch.cuda.empty_cache()
                phases["train"] = True
                atomic_write_json(state, state_path)
            if stop.requested():
                raise StopRequested("stop requested between phases")
            if not phases["thresholds"]:
                models = {"crop": load_net(nets["crop"], source / f"fold_{fold}" / "models"
                                           / "crop.pt", context.device)}
                for key in active:
                    models[key] = load_net(nets[key], fold_dir / "models" / f"{key}.pt",
                                           context.device)
                probabilities, target, case_index, case_ids = validation_probabilities_physical(
                    records(split["val_emidec"] + split["val_myops"]), models,
                    {key: key for key in active}, context.device, geometry["roi_extent_mm"],
                    geometry["roi_size"], geometry["full_extent_mm"], geometry["full_size"],
                    geometry["percentile"], roi_rule=geometry["roi_rule"])
                tuned = tune_thresholds(probabilities, target, case_index, case_ids,
                                        config.eval.threshold_grid_start,
                                        config.eval.threshold_grid_stop,
                                        config.eval.threshold_grid_step)
                atomic_write_json(tuned, fold_dir / "thresholds.json")
                phases["thresholds"] = True
                atomic_write_json(state, state_path)
                logger.event(prefix + "thresholds " + ", ".join(
                    f"{k} myo={v['myo']:.3f} scar={v['scar']:.3f}" for k, v in tuned.items()),
                    fold=fold, kind="thresholds")
            logger.event(f"{prefix}done in {time.perf_counter() - fold_start:.0f} s",
                         fold=fold, kind="fold_done")
            if stop.requested():
                raise StopRequested("stop requested after fold")
    except StopRequested as reason:
        logger.event(f"stopped cleanly ({reason}). Resume with the same command.",
                     kind="stopped")
    else:
        logger.event(f"controls CV finished in {time.perf_counter() - started:.0f} s "
                     f"this session", kind="cv_done")
    stop.uninstall()
    logger.close()


def command_status(args) -> None:
    out = Path(args.out)
    if not (out / "state.json").exists():
        print(f"no run at {out}")
        return
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    print(f"run: {out}   started {state.get('started')}")
    for fold, phases in state["folds"].items():
        line = f"  fold {fold}: " + "  ".join(f"{p}:{'done' if phases[p] else '-'}"
                                             for p in PHASES)
        checkpoints = out / f"fold_{fold}" / "checkpoints"
        if checkpoints.exists() and not phases["train"]:
            finals = sorted(p.name.split(".")[0] for p in checkpoints.glob("*.final.pt"))
            partial = sorted(p.name.split(".")[0] for p in checkpoints.glob("*.progress.pt"))
            line += f"   [stages done: {finals or '-'}; in progress: {partial or '-'}]"
        print(line)
    if (out / "STOP").exists():
        print("  STOP file present")


# --------------------------------------------------------------------------- #
# features: per-patient metrics and scar components, one code path for all models
# --------------------------------------------------------------------------- #

def patient_extras(patient: dict, masks: dict) -> dict:
    """Myocardium AVD and raw-scar HD95 / AVD from the masks describe_case returns."""
    spacing = masks["spacing"]
    unit = spacing[0] * spacing[1] * spacing[2]
    myo, gt_myo = masks["myocardium"], masks["gt_myocardium"]
    scar, gt_scar = masks["labels"] > 0, masks["gt_scar"]
    as_t = torch.from_numpy
    return {**patient,
            "avd_myo_mm3": abs(int(myo.sum()) - int(gt_myo.sum())) * unit,
            "hd95_scar_raw": (hd95(as_t(scar), as_t(gt_scar), spacing)
                              if scar.any() and gt_scar.any() else float("nan")),
            "avd_scar_raw_mm3": abs(int(scar.sum()) - int(gt_scar.sum())) * unit,
            "scar_pred_raw": bool(scar.any())}


def command_features(args) -> None:
    config, context, source, geometry, index = setup(args)
    out = Path(args.out)
    assignment = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    if not all(all(p.values()) for p in state["folds"].values()):
        raise SystemExit("train is not finished (see `status`)")
    n_folds = assignment["n_folds"]
    device = context.device
    crops, v1_cascades, v1_thresholds, controls, control_thresholds = [], [], [], {}, {}
    for fold in range(n_folds):
        nets = fresh_models(config)
        crops.append(load_net(nets["crop"], source / f"fold_{fold}" / "models" / "crop.pt", device))
        v1_cascades.append({key: load_net(nets[key], source / f"fold_{fold}" / "models"
                                          / f"{key}.pt", device) for key in ("myo", "scar")})
        v1_thresholds.append(json.loads((source / f"fold_{fold}" / "thresholds.json")
                                        .read_text("utf-8")))
        tuned = json.loads((out / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        for key in (k for k in CONTROLS if k in tuned):   # a run may train a subset
            controls.setdefault(key, []).append(
                load_net(nets[key], out / f"fold_{fold}" / "models" / f"{key}.pt", device))
            control_thresholds.setdefault(key, []).append(tuned[key])
    mean_of = lambda ts: {k: float(np.mean([t[k] for t in ts])) for k in ("myo", "scar")}  # noqa: E731

    def describe(record, model: str, folds: list[int], detector) -> tuple[dict, list]:
        """One patient by the cascade / control of ``folds`` (one fold or all five)."""
        if model == "v1":
            cascades = [v1_cascades[k] for k in folds]
            thresholds = (v1_thresholds[folds[0]] if len(folds) == 1
                          else mean_of(v1_thresholds))
            patient, rows, masks = describe_case(
                record, {"crop": detector, **cascades[0]}, thresholds, geometry, device,
                cascades=cascades if len(folds) > 1 else None, return_masks=True)
        else:
            nets = [controls[model][k] for k in folds]
            thresholds = (control_thresholds[model][folds[0]] if len(folds) == 1
                          else mean_of(control_thresholds[model]))
            predictor = lambda image, spacing, centre: predict_controls(  # noqa: E731
                image, spacing, nets, model, centre, geometry["roi_extent_mm"],
                geometry["roi_size"], geometry["percentile"])
            patient, rows, masks = describe_case(record, {"crop": detector}, thresholds,
                                                 geometry, device, return_masks=True,
                                                 predictor=predictor)
        return patient_extras(patient, masks), rows

    started = time.perf_counter()
    models = [m for m in MODELS if not args.models or m in args.models.split(",")]
    for model in models:
        target = out / "features" / model
        target.mkdir(parents=True, exist_ok=True)
        tables = {"oof": ([], []), "test": ([], []), "test_ens": ([], [])}
        for fold in range(n_folds):
            split = json.loads((out / f"fold_{fold}" / "split.json").read_text("utf-8"))
            for cohort, ids, folds, detector in (
                    ("oof", split["heldout_emidec"] + split["heldout_myops"], [fold],
                     crops[fold]),
                    ("test", assignment["emidec_test"], [fold], crops)):
                patients, components = tables[cohort]
                for case_id in ids:
                    patient, rows = describe(index[case_id], model, folds, detector)
                    patients.append({**patient, "fold": fold})
                    components.extend({**row, "fold": fold} for row in rows)
        patients, components = tables["test_ens"]
        for case_id in assignment["emidec_test"]:
            patient, rows = describe(index[case_id], model, list(range(n_folds)), crops)
            patients.append({**patient, "fold": -1})
            components.extend({**row, "fold": -1} for row in rows)
        for cohort, (patients, components) in tables.items():
            pd.DataFrame(patients).to_csv(target / f"patients_{cohort}.csv", index=False)
            frame = pd.DataFrame(components)
            if frame.empty:
                frame = pd.DataFrame(columns=["case_id", "fold", "size_voxels", "overlap_voxels",
                                              "is_true", *FEATURES])
            frame.to_csv(target / f"components_{cohort}.csv", index=False)
        print(f"{model}: {time.perf_counter() - started:.0f} s", flush=True)

    if "v1" in models:
        # sanity: v1 with every component kept must reproduce the CV raw scores of cv_freq
        scores = pd.read_csv(source / "summary" / "all_scores.csv")
        patients = pd.read_csv(out / "features" / "v1" / "patients_oof.csv")
        comps = pd.read_csv(out / "features" / "v1" / "components_oof.csv")
        ours = patient_dice(comps, patients, np.ones(len(comps), bool))
        ref = (scores[(scores.cohort == "oof") & (scores.variant == "raw")]
               .set_index("case_id").loc[patients.case_id])
        print(f"sanity v1 OOF: max |Dice scar - cv_freq raw| = "
              f"{np.abs(ours - ref.dice_scar.to_numpy()).max():.2e}; "
              f"max |Dice myo - cv_freq| = "
              f"{np.abs(patients.dice_myo.to_numpy() - ref.dice_myo.to_numpy()).max():.2e}")


# --------------------------------------------------------------------------- #
# evaluate: component classifier (procedure of REPORT §10.8) and paired comparisons
# --------------------------------------------------------------------------- #

def classifier(comps: pd.DataFrame, patients: pd.DataFrame, columns: list[str],
               tests: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> dict:
    """L2 (A): outer leave-fold-out on OOF, final fit on all OOF applied to the test sets."""
    sc.COLUMNS = list(columns)
    keep = np.zeros(len(comps), bool)
    choices = []
    for fold in sorted(comps.fold.unique()):
        held = (comps.fold == fold).to_numpy()
        choice, _ = sc.select("l2_A", comps[~held], patients[patients.fold != fold])
        keep[held] = sc.fit_predict("l2", comps[~held], comps[held], choice["C"]) >= choice["t"]
        choices.append({"fold": int(fold), **choice})
    final, _ = sc.select("l2_A", comps, patients)
    result = {"oof_keep": keep, "choices": choices, "final": final, "test": {}}
    for name, (test_comps, test_patients) in tests.items():
        kept = (sc.fit_predict("l2", comps, test_comps, final["C"]) >= final["t"]
                if len(test_comps) else np.zeros(0, bool))
        result["test"][name] = per_fold_dice(test_comps, test_patients, kept), kept
    return result


def per_fold_dice(comps: pd.DataFrame, patients: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    """patient_dice within each fold: the same test patient appears once per fold model."""
    dice = np.zeros(len(patients))
    for fold in patients.fold.unique():
        rows = (patients.fold == fold).to_numpy()
        selector = (comps.fold == fold).to_numpy()
        dice[rows] = patient_dice(comps[selector], patients[rows], keep[selector])
    return dice


def scar_predicted(comps: pd.DataFrame, patients: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    kept = comps[keep].groupby("case_id").size()
    return patients.case_id.map(lambda c: c in kept.index).to_numpy()


def paired(a: np.ndarray, b: np.ndarray, levels=(0.95, 1 - 0.05 / N_COMPARISONS)) -> dict:
    """Mean of a - b with percentile bootstrap intervals over patients."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    index = np.random.default_rng(SEED).integers(0, len(diff), (BOOTSTRAP, len(diff)))
    means = diff[index].mean(axis=1)
    out = {"delta": round(float(diff.mean()), 4)}
    for level in levels:
        tail = (1 - level) / 2
        out[f"ci{level * 100:.2f}"] = [round(float(np.quantile(means, tail)), 4),
                                      round(float(np.quantile(means, 1 - tail)), 4)]
    return out


def verdict(ci: list[float]) -> str:
    return "v1 better" if ci[0] > 0 else "v1 worse" if ci[1] < 0 else "indistinguishable"


def command_evaluate(args) -> None:
    out = Path(args.out)
    feats = out / "features"
    results, oof_tables, test_tables = {}, {}, {}
    for model in MODELS:
        load = lambda name: pd.read_csv(feats / model / name)  # noqa: E731
        comps, patients = load("components_oof.csv"), load("patients_oof.csv")
        tests = {name: (load(f"components_{name}.csv"), load(f"patients_{name}.csv"))
                 for name in ("test", "test_ens")}
        variants = {"hand5": list(FEATURES),
                    "hand4_no_uncertainty": [f for f in FEATURES if f != "uncertainty"]}
        model_result = {}
        for variant, columns in variants.items():
            if variant != "hand5" and model == "v1":
                continue
            fitted = classifier(comps, patients, columns, tests)
            model_result[variant] = fitted
        results[model] = model_result
        main = model_result["hand5"]
        oof = patients[["case_id", "dataset", "has_true_scar", "fold", "dice_myo", "hd95_myo",
                        "avd_myo_mm3", "hd95_scar_raw", "avd_scar_raw_mm3",
                        "scar_pred_raw"]].copy()
        oof["dice_scar_raw"] = patient_dice(comps, patients, np.ones(len(comps), bool))
        oof["dice_scar_l2"] = patient_dice(comps, patients, main["oof_keep"])
        oof["scar_pred_l2"] = scar_predicted(comps, patients, main["oof_keep"])
        if "hand4_no_uncertainty" in model_result:
            oof["dice_scar_l2_hand4"] = patient_dice(
                comps, patients, model_result["hand4_no_uncertainty"]["oof_keep"])
        oof_tables[model] = oof.set_index("case_id")
        test_comps, test_patients = tests["test_ens"]
        dice_l2, kept = main["test"]["test_ens"]
        test = test_patients[["case_id", "has_true_scar", "dice_myo", "hd95_myo", "avd_myo_mm3",
                              "hd95_scar_raw", "avd_scar_raw_mm3", "scar_pred_raw"]].copy()
        test["dice_scar_raw"] = patient_dice(test_comps, test_patients,
                                             np.ones(len(test_comps), bool))
        test["dice_scar_l2"] = dice_l2
        test["scar_pred_l2"] = scar_predicted(test_comps, test_patients, kept)
        test_tables[model] = test.set_index("case_id")
        per_fold = tests["test"][1].assign(
            dice_scar_raw=per_fold_dice(tests["test"][0], tests["test"][1],
                                        np.ones(len(tests["test"][0]), bool)),
            dice_scar_l2=main["test"]["test"][0])
        results[model]["test_per_fold"] = (
            per_fold.groupby("fold")[["dice_myo", "dice_scar_raw", "dice_scar_l2"]].mean())
        pd.concat([oof.assign(model=model)]).to_csv(out / f"oof_patients_{model}.csv")
        test.assign(model=model).to_csv(out / f"test_ens_patients_{model}.csv", index=False)

    def describe_model(model: str) -> dict:
        o, t = oof_tables[model], test_tables[model]
        path_o, norm_o = o[o.has_true_scar], o[~o.has_true_scar]
        path_t, norm_t = t[t.has_true_scar], t[~t.has_true_scar]
        per_fold = results[model]["test_per_fold"]
        block = {
            "oof": {"n": len(o), "dice_myo": round(o.dice_myo.mean(), 4),
                    "hd95_myo_mm": round(o.hd95_myo.mean(), 3),
                    "avd_myo_mm3": round(o.avd_myo_mm3.mean(), 1),
                    "dice_scar_path_raw": round(path_o.dice_scar_raw.mean(), 4),
                    "hd95_scar_path_raw_mm": round(path_o.hd95_scar_raw.mean(), 3),
                    "avd_scar_path_raw_mm3": round(path_o.avd_scar_raw_mm3.mean(), 1),
                    "dice_scar_all_l2": round(o.dice_scar_l2.mean(), 4),
                    "fp_normals_raw": f"{int(norm_o.scar_pred_raw.sum())}/{len(norm_o)}",
                    "fp_normals_l2": f"{int(norm_o.scar_pred_l2.sum())}/{len(norm_o)}",
                    "missed_path_l2": f"{int((~path_o.scar_pred_l2).sum())}/{len(path_o)}",
                    "dice_myo_MyoPS": round(o[o.dataset == "MyoPS"].dice_myo.mean(), 4),
                    "dice_scar_path_raw_MyoPS":
                        round(path_o[path_o.dataset == "MyoPS"].dice_scar_raw.mean(), 4)},
            "test_ensemble": {"dice_myo": round(t.dice_myo.mean(), 4),
                              "hd95_myo_mm": round(t.hd95_myo.mean(), 3),
                              "dice_scar_path_raw": round(path_t.dice_scar_raw.mean(), 4),
                              "hd95_scar_path_raw_mm": round(path_t.hd95_scar_raw.mean(), 3),
                              "dice_scar_all_l2": round(t.dice_scar_l2.mean(), 4),
                              "fp_normals_l2": f"{int(norm_t.scar_pred_l2.sum())}/{len(norm_t)}",
                              "missed_path_l2": f"{int((~path_t.scar_pred_l2).sum())}/{len(path_t)}"},
            "test_per_fold_mean_sd": {c: [round(per_fold[c].mean(), 4), round(per_fold[c].std(), 4)]
                                      for c in per_fold.columns},
            "classifier_final": {k: v for k, v in results[model]["hand5"]["final"].items()},
        }
        if "dice_scar_l2_hand4" in o:
            block["oof"]["dice_scar_all_l2_hand4"] = round(o.dice_scar_l2_hand4.mean(), 4)
        return block

    summary = {"preregistration": "JOURNAL.md 2026-10-11", "bootstrap": BOOTSTRAP, "seed": SEED,
               "models": {m: describe_model(m) for m in MODELS}, "primary": {},
               "secondary": {}}
    v1o, v1t = oof_tables["v1"], test_tables["v1"]
    for key in CONTROLS:
        o, t = oof_tables[key].loc[v1o.index], test_tables[key].loc[v1t.index]
        path = v1o.has_true_scar.to_numpy()
        p1 = paired(v1o.dice_myo, o.dice_myo)
        p2 = paired(v1o.dice_scar_raw[path], o.dice_scar_raw[path])
        bonferroni = f"ci{(1 - 0.05 / N_COMPARISONS) * 100:.2f}"
        summary["primary"][key] = {
            "P1_dice_myo_oof105": {**p1, "verdict95": verdict(p1["ci95.00"]),
                                   "verdict_bonferroni": verdict(p1[bonferroni])},
            "P2_dice_scar_path_raw_oof79": {**p2, "verdict95": verdict(p2["ci95.00"]),
                                            "verdict_bonferroni": verdict(p2[bonferroni])}}
        tpath = v1t.has_true_scar.to_numpy()
        summary["secondary"][key] = {
            "oof_dice_scar_all_l2": paired(v1o.dice_scar_l2, o.dice_scar_l2, (0.95,)),
            "oof_hd95_myo": paired(v1o.hd95_myo, o.hd95_myo, (0.95,)),
            "test_ens_dice_myo": paired(v1t.dice_myo, t.dice_myo, (0.95,)),
            "test_ens_dice_scar_path_raw": paired(v1t.dice_scar_raw[tpath],
                                                  t.dice_scar_raw[tpath], (0.95,)),
            "test_ens_dice_scar_all_l2": paired(v1t.dice_scar_l2, t.dice_scar_l2, (0.95,))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    for key, version in VERSIONS.items():
        block = summary["models"][key]
        t, o = block["test_ensemble"], block["oof"]
        target = ROOT / "outputs" / "versions" / version
        target.mkdir(parents=True, exist_ok=True)
        (target / "summary.json").write_text(json.dumps({
            "version": version, "test_dice_myo": t["dice_myo"],
            "test_hd95_myo_mm": t["hd95_myo_mm"],
            "test_dice_scar_pathological_raw": t["dice_scar_path_raw"],
            "test_dice_scar_all_l2": t["dice_scar_all_l2"],
            "test_false_scar_normals_l2": t["fp_normals_l2"],
            "oof_dice_myo": o["dice_myo"], "oof_dice_scar_pathological_raw": o["dice_scar_path_raw"],
            "oof_dice_scar_all_l2": o["dice_scar_all_l2"],
            "oof_false_scar_normals_l2": o["fp_normals_l2"],
            "source": str(out / "summary.json")}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "status", "features", "evaluate"))
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--source", default="outputs/cv_freq",
                        help="CV run whose folds, splits, CropNets and v1 cascades are used")
    parser.add_argument("--out", default="outputs/cv_controls")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", default=None, help="train: subset, e.g. 0,1")
    parser.add_argument("--models", default=None, help="features: subset of v1,b2,ba,b25")
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    parser.add_argument("--controls", default=None,
                        help="train: subset of b2,ba,b25 (default: all three)")
    parser.add_argument("--train-seed", type=int, default=None,
                        help="train: seed of initialisation, batch order and augmentation "
                             "(default: the config seed); folds and splits come from --source")
    args = parser.parse_args()
    {"train": command_train, "status": command_status, "features": command_features,
     "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
