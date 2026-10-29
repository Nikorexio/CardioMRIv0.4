"""Re-run threshold selection, evaluation and statistics for a finished run.

Training and evaluation are separable: the weights of a run are on disk, so a
change in the inference path (a better ROI rule, a different threshold grid, a
new metric) should not cost another training run.  This script reads a run
directory, reuses its checkpoints and configuration, and rewrites the evaluation
artefacts -- by default into a sibling directory so the original stays intact.

    python scripts/evaluate_run.py --run outputs/runs/gpu_full \\
        --out outputs/runs/gpu_full_eval --device cuda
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
from cardiomri_gpu.datasets import build_slice_cache, emidec_records, myops_records
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.inference import (Thresholds, evaluate_records, tune_thresholds,
                                     validation_probabilities,
                                     validation_probabilities_volumes)
from cardiomri_gpu.models import build_models

MODEL_MAP = {
    "FibroSegNet": "fib",
    "UNet2D_proxy": "b2",
    "Attention2D_proxy": "ba",
    "UNet2p5D_proxy": "b25",
}
MYOPS_MODELS = {"FibroSegNet": "fib", "UNet2D_proxy": "b2"}


def config_from_manifest(manifest: dict) -> RunConfig:
    config = load_config(None)
    data = manifest.get("config", {})
    for section in ("data", "model", "loss", "train", "eval"):
        target = getattr(config, section)
        for key, value in data.get(section, {}).items():
            if hasattr(target, key):
                setattr(target, key, value)
    for key in ("name", "device", "precision", "seed", "strict_determinism"):
        if key in data:
            setattr(config, key, data[key])
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="finished run directory")
    parser.add_argument("--out", default=None, help="where to write (default: <run>_eval)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--no-myops", action="store_true")
    args = parser.parse_args()

    run = Path(args.run)
    manifest = json.loads((run / "results" / "run_manifest.json").read_text(encoding="utf-8"))
    config = config_from_manifest(manifest)
    if args.bootstrap is not None:
        config.eval.bootstrap = args.bootstrap
    out = Path(args.out) if args.out else run.parent / f"{run.name}_eval"
    (out / "results").mkdir(parents=True, exist_ok=True)

    context = RunContext.create(args.device, config.seed, config.precision,
                                config.strict_determinism)
    print(f"device: {context.info.name} ({context.device}); source run: {run}", flush=True)

    models = build_models(config.model.channels, config.model.cbam_reduction,
                          config.model.num_classes, config.model.pde_steps,
                          config.model.crop_channels)
    for key, module in models.items():
        path = run / "models" / f"{key}.pt"
        if path.exists():
            module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        module.to(context.device).eval()

    records = emidec_records(config.data.emidec_root, config.data.split_manifest)
    val_records = [r for r in records if r.split == "val"]
    test_records = [r for r in records if r.split == "test"]
    roi_norm = manifest.get("roi_norm")
    percentile = (config.data.percentile_low, config.data.percentile_high)

    start = time.perf_counter()
    if config.data.roi_mode == "fixed":
        cache = build_slice_cache(val_records, roi_norm, config.data.roi_size,
                                  context.device, percentile, "fixed",
                                  config.data.crop_margin, None)
        probabilities = validation_probabilities(models, cache, MODEL_MAP)
        thresholds = tune_thresholds(probabilities, cache.target, cache.case_index,
                                     cache.case_ids, config.eval.threshold_grid_start,
                                     config.eval.threshold_grid_stop,
                                     config.eval.threshold_grid_step)
    else:
        probabilities, target, case_index, case_ids = validation_probabilities_volumes(
            val_records, models, MODEL_MAP, None, config.data.roi_size, context.device,
            percentile, config.data.crop_margin, config.data.full_size)
        thresholds = tune_thresholds(probabilities, target, case_index, case_ids,
                                     config.eval.threshold_grid_start,
                                     config.eval.threshold_grid_stop,
                                     config.eval.threshold_grid_step)
    context.synchronize()
    threshold_seconds = time.perf_counter() - start
    (out / "results" / "thresholds_validation_pathology_sensitive.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8")
    print("thresholds:", {k: (round(v["myo"], 3), round(v["scar"], 3))
                          for k, v in thresholds.items()}, flush=True)

    threshold_objects = {k: Thresholds(v["myo"], v["scar"]) for k, v in thresholds.items()}
    inference_roi = roi_norm if config.data.roi_mode == "fixed" else None

    start = time.perf_counter()
    emidec = pd.DataFrame(evaluate_records(test_records, models, MODEL_MAP, threshold_objects,
                                           inference_roi, config.data.roi_size, context.device,
                                           percentile, config.data.crop_margin,
                                           config.data.full_size))
    emidec.to_csv(out / "results" / "measured_emidec_patient_pathology_sensitive.csv",
                  index=False)
    context.synchronize()
    eval_emidec_seconds = time.perf_counter() - start
    print(emidec.groupby("model")[["dice_myo", "dice_scar", "hd95_myo", "hd95_scar"]].mean(),
          flush=True)

    myops = pd.DataFrame()
    eval_myops_seconds = 0.0
    if config.eval.evaluate_myops and not args.no_myops:
        start = time.perf_counter()
        myops = pd.DataFrame(evaluate_records(myops_records(config.data.myops_root), models,
                                              MYOPS_MODELS, threshold_objects, inference_roi,
                                              config.data.roi_size, context.device, percentile,
                                              config.data.crop_margin, config.data.full_size))
        myops.to_csv(out / "results" / "measured_myops_patient_pathology_sensitive.csv",
                     index=False)
        context.synchronize()
        eval_myops_seconds = time.perf_counter() - start
        print(myops.groupby("model")[["dice_myo", "dice_scar"]].mean(), flush=True)

    bootstrap = stats.bootstrap_tables(emidec, myops, config.seed, config.eval.bootstrap,
                                       context.device)
    bootstrap.to_csv(out / "results" / "bootstrap_95ci_pathology_sensitive.csv", index=False)
    controls = [name for name in MODEL_MAP if name != stats.FIBRO]
    stats.paired_effects(emidec, myops, stats.FIBRO, controls, "UNet2D_proxy", config.seed,
                         config.eval.bootstrap, context.device).to_csv(
        out / "results" / "paired_effects_bootstrap.csv", index=False)
    comparison = stats.publication_comparison(
        emidec, myops, bootstrap, stats.FIBRO,
        evidence_level=f"REAL_PATIENT_{context.device.type.upper()}_{config.data.roi_mode.upper()}ROI_NONEXACT",
        note="re-evaluated from the stored checkpoints of " + run.name)
    comparison.to_csv(out / "results" / "D_measured_vs_reference.csv", index=False)
    counts = comparison.status_vs_publication.value_counts().to_dict() if len(comparison) else {}

    new_manifest = dict(manifest)
    new_manifest["name"] = out.name
    new_manifest["reevaluated_from"] = str(run)
    new_manifest["timings"] = dict(manifest.get("timings", {}))
    new_manifest["timings"].update({
        "threshold_seconds": threshold_seconds,
        "eval_emidec_seconds": eval_emidec_seconds,
        "eval_myops_seconds": eval_myops_seconds,
    })
    new_manifest["D_counts"] = {"PASS": int(counts.get("PASS", 0)),
                                "REVIEW": int(counts.get("REVIEW", 0)),
                                "FAIL": int(counts.get("FAIL", 0))}
    (out / "results" / "run_manifest.json").write_text(
        json.dumps(new_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("training.json", "fixed_roi_config.json"):
        source = run / "results" / name
        if source.exists():
            (out / "results" / name).write_text(source.read_text(encoding="utf-8"),
                                                encoding="utf-8")
    print(f"done: {out}  D={new_manifest['D_counts']}", flush=True)


if __name__ == "__main__":
    main()
