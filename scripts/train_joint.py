"""Joint training on EMIDEC + MyoPS brought onto one physical grid.

Rationale
---------
Two earlier results frame this run.  ``scripts/domain_gap.py`` showed the cohorts
differ almost entirely in *sampling*, not anatomy: identical heart size in
millimetres (73.0 vs 72.9 mm), identical field of view, but half the pixel pitch
in MyoPS, so twice the pixels.  ``scripts/cropnet_transfer.py`` then showed that
adapting only the detector to MyoPS destroys EMIDEC (Dice 0.830 -> 0.303) --
catastrophic forgetting, because the two cohorts look like different problems to
a network that works in pixels.

So the fix is applied before training, not after: both cohorts are resampled onto
a common physical grid (:mod:`cardiomri_gpu.geometry`), and **all three stages**
-- CropNet, MyoSegNet, ScarSegNet -- plus the three control baselines are trained
once on the union.  Neither cohort is decimated: the ROI pitch is MyoPS's native
0.729 mm/px and EMIDEC is upsampled to it.

Splits are patient-wise and fixed: EMIDEC keeps its canonical 70/10/20
(seed 2026, same file as every earlier run, so EMIDEC test stays comparable),
MyoPS is split 13/4/8 by ``data/myops_split_seed2026.csv``.  MyoPS test patients
are never seen in training -- but this is joint training, so MyoPS is no longer
*zero-shot*, and the outputs say so.

    python scripts/train_joint.py --out outputs/runs/joint --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu import stats
from cardiomri_gpu.config import RunConfig, load_config
from cardiomri_gpu.datasets import (build_physical_cache, class_weights_from, decode_label,
                                    emidec_records, heart_region, load_case, myops_records,
                                    read_split_manifest)
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.engine import Trainer
from cardiomri_gpu.geometry import mask_centre
from cardiomri_gpu.inference import (DEFAULT_ROI_RULE, Thresholds, locate_heart,
                                     predict_volume_physical, tune_thresholds,
                                     validation_probabilities_physical)
from cardiomri_gpu.metrics import absolute_volume_difference, dice, hd95, uncertainty_error_auc
from cardiomri_gpu.models import build_models, parameter_count

MODEL_MAP = {
    "FibroSegNet": "fib",
    "UNet2D_proxy": "b2",
    "Attention2D_proxy": "ba",
    "UNet2p5D_proxy": "b25",
}
EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"


def split_records(emidec_manifest: str, myops_manifest: str):
    emidec = emidec_records(EMIDEC_ROOT, emidec_manifest)
    myops_split = read_split_manifest(myops_manifest)
    myops = myops_records(MYOPS_ROOT)
    for record in myops:
        object.__setattr__(record, "split", myops_split.get(record.case_id, "train"))
    return emidec, myops


@torch.no_grad()
def score_case(record, models, thresholds: Thresholds, geometry: dict, device: torch.device,
               model_key: str = "fib", centre=None, oracle: bool = False) -> dict:
    image, label, spacing = load_case(record, device)
    if oracle:
        centre = mask_centre(heart_region(label, record.dataset).any(dim=0))
    prediction = predict_volume_physical(image, spacing, models, model_key,
                                         geometry["roi_extent_mm"], geometry["roi_size"],
                                         geometry["full_extent_mm"], geometry["full_size"],
                                         geometry["percentile"], centre)
    gt_myo, gt_scar = decode_label(label, record.dataset)
    as_volume = lambda t: t.permute(1, 2, 0).contiguous()  # noqa: E731
    myocardium = as_volume(prediction.myocardium >= thresholds.myo)
    scar = as_volume(prediction.scar >= thresholds.scar)
    physical = tuple(float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3])
    row = {
        "dataset": record.dataset, "case_id": record.case_id,
        # from the ground truth, not the case name: MyoPS ids ("MyoPS_101") carry
        # no N/P prefix, and every MyoPS patient has scar
        "case_group": "pathological" if bool(gt_scar.any()) else "normal",
        "model": "FibroSegNet" if model_key == "fib" else model_key,
        "dice_myo": dice(myocardium, as_volume(gt_myo)),
        "dice_scar": dice(scar, as_volume(gt_scar)),
        "hd95_myo": hd95(myocardium, as_volume(gt_myo), physical),
        "hd95_scar": hd95(scar, as_volume(gt_scar), physical),
        "avd_myo": absolute_volume_difference(myocardium, as_volume(gt_myo)),
        "avd_scar": absolute_volume_difference(scar, as_volume(gt_scar)),
        "scar_pred_nonempty": bool(scar.any()),
    }
    if prediction.uncertainty is not None:
        try:
            row["uncertainty_error_auc"] = uncertainty_error_auc(
                as_volume(prediction.uncertainty), scar, as_volume(gt_scar))
        except Exception:
            row["uncertainty_error_auc"] = float("nan")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--out", default="outputs/runs/joint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--emidec-manifest", default="data/emidec_manifest_seed2026.csv")
    parser.add_argument("--myops-manifest", default="data/myops_split_seed2026.csv")
    parser.add_argument("--roi-rule", default=DEFAULT_ROI_RULE, choices=("freq", "peak"),
                        help="ROI-centre rule (REPORT §10.7); 'peak' reproduces runs "
                             "made before 2026-09-23")
    parser.add_argument("--roi-extent-mm", type=float, default=140.0)
    parser.add_argument("--full-extent-mm", type=float, default=360.0)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--split-no-reflow", action="store_true",
                        help="train with no-reflow (EMIDEC label 4) as its own class 3; "
                             "predictions are merged back into scar for evaluation")
    parser.add_argument("--emidec-only", action="store_true",
                        help="control run: same physical grid and recipe, EMIDEC-only "
                             "training, still evaluated on both cohorts -- separates the "
                             "effect of unified geometry from the effect of joint data")
    args = parser.parse_args()

    config: RunConfig = load_config(args.config)
    if args.bootstrap is not None:
        config.eval.bootstrap = args.bootstrap
    if args.split_no_reflow:
        config.model.num_classes = 4
    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    geometry = {"roi_extent_mm": args.roi_extent_mm, "roi_size": config.data.roi_size,
                "full_extent_mm": args.full_extent_mm, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": args.roi_rule}
    print(f"device: {context.info.name} ({context.device}); "
          f"ROI {args.roi_extent_mm} mm -> {config.data.roi_size} px "
          f"({args.roi_extent_mm / config.data.roi_size:.4f} mm/px)", flush=True)

    emidec, myops = split_records(args.emidec_manifest, args.myops_manifest)
    train_records = [r for r in (emidec if args.emidec_only else emidec + myops)
                     if r.split == "train"]
    val_records = [r for r in emidec + myops if r.split == "val"]
    test_records = [r for r in emidec + myops if r.split == "test"]
    print(f"patients: train {len(train_records)} "
          f"(EMIDEC {sum(r.dataset == 'EMIDEC' for r in train_records)}, "
          f"MyoPS {sum(r.dataset == 'MyoPS' for r in train_records)}), "
          f"val {len(val_records)}, test {len(test_records)}", flush=True)

    timings: dict[str, float] = {}
    start = time.perf_counter()
    cache = build_physical_cache(train_records, context.device, args.roi_extent_mm,
                                 config.data.roi_size, args.full_extent_mm,
                                 config.data.full_size, geometry["percentile"],
                                 split_no_reflow=args.split_no_reflow)
    context.synchronize()
    timings["preprocess_seconds"] = time.perf_counter() - start
    print(f"slices: {len(cache)} "
          f"(EMIDEC {int((cache.dataset_index == 0).sum())}, "
          f"MyoPS {int((cache.dataset_index == 1).sum())}); "
          f"cache {cache.nbytes() / 1024 ** 2:.0f} MB; "
          f"{timings['preprocess_seconds']:.1f} s", flush=True)

    weights = class_weights_from(cache, config.model.num_classes)
    print(f"class weights: {[round(float(w), 4) for w in weights]}", flush=True)

    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels)
    trainer = Trainer(models, config, context, weights)
    results = trainer.fit(cache)
    timings["train_seconds"] = sum(r.seconds for r in results.values())
    for key, module in models.items():
        torch.save(module.state_dict(), out / "models" / f"{key}.pt")
    (out / "results" / "training.json").write_text(json.dumps({
        "stages": {k: v.to_dict() for k, v in results.items()},
        "parameters": {k: parameter_count(m) for k, m in models.items()},
        "device": context.info.to_dict(), "precision": config.precision,
        "total_train_seconds": timings["train_seconds"],
    }, indent=2), encoding="utf-8")
    del cache
    if context.device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ thresholds
    start = time.perf_counter()
    probabilities, target, case_index, case_ids = validation_probabilities_physical(
        val_records, models, MODEL_MAP, context.device, args.roi_extent_mm,
        config.data.roi_size, args.full_extent_mm, config.data.full_size,
        geometry["percentile"], roi_rule=args.roi_rule)
    thresholds = tune_thresholds(probabilities, target, case_index, case_ids,
                                 config.eval.threshold_grid_start,
                                 config.eval.threshold_grid_stop,
                                 config.eval.threshold_grid_step)
    context.synchronize()
    timings["threshold_seconds"] = time.perf_counter() - start
    (out / "results" / "thresholds_validation_pathology_sensitive.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8")
    print("thresholds:", {k: (round(v["myo"], 3), round(v["scar"], 3))
                          for k, v in thresholds.items()}, flush=True)
    threshold_objects = {k: Thresholds(v["myo"], v["scar"]) for k, v in thresholds.items()}

    # ------------------------------------------------------------ evaluation
    start = time.perf_counter()
    rows, oracle_rows = [], []
    for record in test_records:
        image, _, spacing = load_case(record, context.device)
        # one detector pass per patient, shared by all four models being scored
        centre = locate_heart(image, spacing, models["crop"], args.full_extent_mm,
                              config.data.full_size, 0.5, geometry["percentile"],
                              rule=args.roi_rule)
        del image
        for name, key in MODEL_MAP.items():
            rows.append(score_case(record, models, threshold_objects[name], geometry,
                                   context.device, key, centre))
            rows[-1]["model"] = name
        oracle_rows.append(score_case(record, models, threshold_objects["FibroSegNet"],
                                      geometry, context.device, "fib", None, oracle=True))
        oracle_rows[-1]["model"] = "FibroSegNet_oracle_roi"
    context.synchronize()
    timings["eval_seconds"] = time.perf_counter() - start

    frame = pd.DataFrame(rows + oracle_rows)
    frame.to_csv(out / "results" / "measured_joint_patient.csv", index=False)
    emidec_frame = frame[(frame.dataset == "EMIDEC") & (frame.model.isin(MODEL_MAP))].copy()
    myops_frame = frame[(frame.dataset == "MyoPS") & (frame.model.isin(MODEL_MAP))].copy()
    emidec_frame.to_csv(out / "results" / "measured_emidec_patient_pathology_sensitive.csv",
                        index=False)
    myops_frame.to_csv(out / "results" / "measured_myops_patient_pathology_sensitive.csv",
                       index=False)

    print("\nEMIDEC test:")
    print(emidec_frame.groupby("model")[["dice_myo", "dice_scar", "hd95_myo"]].mean(), flush=True)
    print("\nMyoPS test (joint training -> NOT zero-shot):")
    print(myops_frame.groupby("model")[["dice_myo", "dice_scar", "hd95_myo"]].mean(), flush=True)
    print("\noracle ROI (diagnostic):")
    print(pd.DataFrame(oracle_rows).groupby("dataset")[["dice_myo", "dice_scar"]].mean(),
          flush=True)

    # ------------------------------------------------------------ statistics
    bootstrap = stats.bootstrap_tables(emidec_frame, myops_frame, config.seed,
                                       config.eval.bootstrap, context.device)
    bootstrap.to_csv(out / "results" / "bootstrap_95ci_pathology_sensitive.csv", index=False)
    comparison = stats.publication_comparison(
        emidec_frame, myops_frame, bootstrap, stats.FIBRO,
        evidence_level=("REAL_PATIENT_GPU_EMIDEC_PHYSICAL_NONEXACT" if args.emidec_only
                        else "REAL_PATIENT_GPU_JOINT_PHYSICAL_NONEXACT"),
        note=("EMIDEC-only training on a common physical grid; MyoPS stays zero-shot"
              if args.emidec_only else
              "joint EMIDEC+MyoPS training on a common physical grid; MyoPS is NOT "
              "zero-shot in this run") + "; MyoPS test is 8 held-out patients, not all 25")
    comparison.to_csv(out / "results" / "D_measured_vs_reference.csv", index=False)
    counts = comparison.status_vs_publication.value_counts().to_dict() if len(comparison) else {}

    manifest = {
        "name": out.name, "config": config.to_dict(), "device": context.info.to_dict(),
        "geometry": {**geometry, "roi_pitch_mm": args.roi_extent_mm / config.data.roi_size,
                     "full_pitch_mm": args.full_extent_mm / config.data.full_size},
        "timings": timings,
        "stage_seconds": {k: v.seconds for k, v in results.items()},
        "stage_samples_per_second": {k: v.samples_per_second for k, v in results.items()},
        "peak_memory_mb": {k: v.peak_memory_mb for k, v in results.items()},
        "patients": {"train": len(train_records), "val": len(val_records),
                     "test": len(test_records),
                     "train_emidec": sum(r.dataset == "EMIDEC" for r in train_records),
                     "train_myops": sum(r.dataset == "MyoPS" for r in train_records)},
        "zero_shot_on_myops": bool(args.emidec_only),
        "split_no_reflow": bool(args.split_no_reflow),
        "emidec_only_training": bool(args.emidec_only),
        "D_counts": {"PASS": int(counts.get("PASS", 0)), "REVIEW": int(counts.get("REVIEW", 0)),
                     "FAIL": int(counts.get("FAIL", 0))},
    }
    (out / "results" / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ndone: {out}  D={manifest['D_counts']}  "
          f"train={timings['train_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
