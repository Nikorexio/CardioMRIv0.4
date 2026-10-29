"""Full metric sheet of a registered pipeline version on EMIDEC test (+ OOF summary).

EMIDEC test is scored by the version's inference mode exactly as `pipeline_version.py
evaluate` does (detector, segmenter ensemble, ROI rule), the component classifier is the
one fitted on the version's out-of-fold components (`outputs/versions/<v>/`), and every
metric of the report is computed on the final masks: Dice, HD95, AVD for myocardium and
scar, scar presence per patient.  Means come with 95 % bootstrap intervals over patients.

    python scripts/full_metrics.py --version v1_ens
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cardiomri_gpu import paths  # noqa: E402

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.datasets import emidec_records  # noqa: E402
from cardiomri_gpu.determinism import RunContext  # noqa: E402
from cardiomri_gpu.metrics import hd95  # noqa: E402
from cardiomri_gpu.models import build_models  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths


def dice_np(a: np.ndarray, b: np.ndarray) -> float:
    if not a.any() and not b.any():
        return 1.0
    return float((2 * (a & b).sum() + 1e-8) / (a.sum() + b.sum() + 1e-8))


def ci(values, samples: int = 10_000, seed: int = 2026) -> list[float]:
    values = np.asarray(values, float)
    index = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    means = values[index].mean(axis=1)
    return [round(float(values.mean()), 4), round(float(np.quantile(means, 0.025)), 4),
            round(float(np.quantile(means, 0.975)), 4)]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1_ens")
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    args = parser.parse_args()
    registry = json.loads((ROOT / "configs" / "pipeline_versions.json").read_text("utf-8"))
    version = registry["versions"][args.version]
    weights = ROOT / paths.resolve(version["weights"])
    results = ROOT / "outputs" / "versions" / args.version
    inference = version["inference"]
    config = load_config(args.config)
    context = RunContext.create("cuda", config.seed, config.precision, False)
    identity = json.loads((weights / "identity.json").read_text(encoding="utf-8"))
    geometry = {"roi_extent_mm": identity["roi_extent_mm"], "roi_size": config.data.roi_size,
                "full_extent_mm": identity["full_extent_mm"], "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": inference["roi_rule"], "myo_mode": inference["myo_mode"]}
    folds = json.loads((weights / "folds.json").read_text(encoding="utf-8"))
    nets = []
    for fold in range(folds["n_folds"]):
        models = build_models(config.model.channels, config.model.cbam_reduction,
                              config.model.num_classes, config.model.pde_steps,
                              config.model.crop_channels)
        for key in ("crop", "myo", "scar"):
            models[key].load_state_dict(torch.load(weights / f"fold_{fold}" / "models" / f"{key}.pt",
                                                   map_location="cpu", weights_only=True))
            models[key].to(context.device).eval()
        nets.append((models, json.loads((weights / f"fold_{fold}" / "thresholds.json")
                                        .read_text("utf-8"))))
    if inference["detector"] != "fold5" or inference["segmenters"] != "ensemble":
        raise SystemExit("full_metrics.py covers the ensemble configuration (fold5 + ensemble)")
    detector = [m["crop"] for m, _ in nets]
    cascades = [{"myo": m["myo"], "scar": m["scar"]} for m, _ in nets]
    thresholds = {k: float(np.mean([t[k] for _, t in nets])) for k in ("myo", "scar")}

    # the version's component classifier, fitted on its out-of-fold components
    final = json.loads((results / "final_choices.json").read_text(encoding="utf-8"))["l2_A"]
    train = pd.read_csv(results / "components_oof.csv")

    records = {r.case_id: r for r in emidec_records(EMIDEC_ROOT, config.data.split_manifest)}
    rows = []
    for case_id in folds["emidec_test"]:
        patient, components, masks = describe_case(
            records[case_id], {"crop": detector, **cascades[0]}, thresholds, geometry,
            context.device, cascades=cascades, tta=inference.get("tta", False),
            return_masks=True)
        labels, spacing = masks["labels"], masks["spacing"]
        raw = labels > 0
        if components:
            frame = pd.DataFrame(components)
            keep_ids = frame.component[sc.fit_predict("l2", train, frame, final["C"])
                                       >= final["t"]].to_numpy()
            kept = np.isin(labels, keep_ids)
        else:
            kept = raw
        gt_scar, gt_myo, myo = masks["gt_scar"], masks["gt_myocardium"], masks["myocardium"]
        unit = spacing[0] * spacing[1] * spacing[2]
        as_t = lambda a: torch.from_numpy(a)  # noqa: E731
        rows.append({
            "case_id": case_id, "pathological": bool(gt_scar.any()),
            "dice_myo": dice_np(myo, gt_myo), "hd95_myo": hd95(as_t(myo), as_t(gt_myo), spacing),
            "avd_myo_mm3": abs(int(myo.sum()) - int(gt_myo.sum())) * unit,
            "dice_scar_raw": dice_np(raw, gt_scar),
            "dice_scar": dice_np(kept, gt_scar),
            "hd95_scar": (hd95(as_t(kept), as_t(gt_scar), spacing) if gt_scar.any() and kept.any()
                          else float("nan")),
            "avd_scar_mm3": abs(int(kept.sum()) - int(gt_scar.sum())) * unit,
            "scar_predicted": bool(kept.any()), "scar_predicted_raw": bool(raw.any()),
        })
        print(f"{case_id}: myo {rows[-1]['dice_myo']:.3f}, scar {rows[-1]['dice_scar']:.3f}",
              flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(results / "full_metrics_test.csv", index=False)
    path, normal = table[table.pathological], table[~table.pathological]
    sheet = {
        "version": args.version, "cohort": "EMIDEC test (20: 13 pathological, 7 normal)",
        "dice_myo": ci(table.dice_myo), "hd95_myo_mm": ci(table.hd95_myo),
        "avd_myo_mm3": ci(table.avd_myo_mm3),
        "dice_scar_all": ci(table.dice_scar), "dice_scar_all_raw": ci(table.dice_scar_raw),
        "dice_scar_pathological": ci(path.dice_scar),
        "dice_scar_pathological_raw": ci(path.dice_scar_raw),
        "hd95_scar_pathological_mm": ci(path.hd95_scar.dropna()),
        "avd_scar_pathological_mm3": ci(path.avd_scar_mm3),
        "scar_presence_sensitivity": f"{int(path.scar_predicted.sum())}/{len(path)}",
        "scar_presence_specificity": f"{int((~normal.scar_predicted).sum())}/{len(normal)}",
        "scar_presence_specificity_raw": f"{int((~normal.scar_predicted_raw).sum())}/{len(normal)}",
        "pathological_without_any_scar": int((path.dice_scar < 1e-6).sum()),
    }
    (results / "full_metrics.json").write_text(json.dumps(sheet, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    print(json.dumps(sheet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
