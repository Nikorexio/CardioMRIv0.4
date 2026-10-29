"""Does MyoSegNet cut scar out of the myocardium?  (REPORT §10.13-10.14)

For every out-of-fold patient with ground-truth scar: the fraction of scar voxels
outside the predicted myocardium, the same for healthy myocardium, and the share
of *missed* scar that lies outside the predicted myocardium.  Uses each fold's own
cascade and ROI rule from the CV directory's identity.

    python scripts/myo_scar_coverage.py --cv outputs/cv_freq
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.config import load_config
from cardiomri_gpu.datasets import decode_label, emidec_records, load_case, myops_records
from cardiomri_gpu.determinism import RunContext
from cardiomri_gpu.inference import locate_heart, predict_volume_physical
from cardiomri_gpu.models import build_models

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", default="outputs/cv_freq")
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    args = parser.parse_args()
    cv = Path(args.cv)
    config = load_config(args.config)
    context = RunContext.create("cuda", config.seed, config.precision, False)
    identity = json.loads((cv / "identity.json").read_text(encoding="utf-8"))
    rule, mode = identity.get("roi_rule", "peak"), identity.get("myo_mode", "myosegnet")
    index = {r.case_id: r for r in emidec_records(EMIDEC_ROOT, config.data.split_manifest)
             + myops_records(MYOPS_ROOT)}
    rows = []
    for fold in range(5):
        models = build_models(config.model.channels, config.model.cbam_reduction,
                              config.model.num_classes, config.model.pde_steps,
                              config.model.crop_channels)
        for key in ("crop", "myo", "scar"):
            models[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                                   map_location="cpu", weights_only=True))
            models[key].to(context.device).eval()
        thresholds = json.loads((cv / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        split = json.loads((cv / f"fold_{fold}" / "split.json").read_text("utf-8"))
        for case_id in split["heldout_emidec"] + split["heldout_myops"]:
            record = index[case_id]
            image, label, spacing = load_case(record, context.device)
            centre = locate_heart(image, spacing, models["crop"], rule=rule)
            prediction = predict_volume_physical(image, spacing, models, "fib", centre=centre,
                                                 myo_mode=mode)
            myo = prediction.myocardium >= thresholds["myo"]
            scar = prediction.scar >= thresholds["scar"]
            gt_myo, gt_scar = decode_label(label, record.dataset)
            if not gt_scar.any():
                continue
            healthy = gt_myo & ~gt_scar
            missed = gt_scar & ~scar
            rows.append({
                "dataset": record.dataset, "case_id": case_id,
                "scar_outside_myo": float((gt_scar & ~myo).sum() / gt_scar.sum()),
                "healthy_outside_myo": float((healthy & ~myo).sum() / healthy.sum()),
                "missed_scar": float(missed.sum() / gt_scar.sum()),
                "missed_outside_myo": float((missed & ~myo).sum() / max(int(missed.sum()), 1)),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(cv / "myo_scar_coverage.csv", index=False)
    columns = ["scar_outside_myo", "healthy_outside_myo", "missed_scar", "missed_outside_myo"]
    print(frame.groupby("dataset")[columns].mean().round(3).to_string())
    print("all:", frame[columns].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
