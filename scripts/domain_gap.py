"""How far apart EMIDEC and MyoPS actually are, in numbers.

Before unifying two cohorts it is worth knowing what differs and by how much,
because the answer decides the unification rule.  For a cascade whose first stage
is a detector, the quantities that matter are physical, not pixel-based:

* **in-plane spacing** (mm per pixel) -- sets how many pixels an organ of a given
  physical size occupies;
* **field of view** (mm covered by the frame) -- sets how much non-cardiac
  anatomy the detector has to reject;
* **heart extent** in millimetres and in pixels -- the two together say whether a
  scale mismatch exists and how large it is;
* **aspect ratio** -- a non-square frame squashed onto a square grid distorts
  anatomy by a factor that differs per cohort;
* **intensity distribution after percentile scaling** and **class prevalence** --
  whether the mismatch is also photometric, not only geometric.

    python scripts/domain_gap.py --out outputs/domain_gap
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomri_gpu.datasets import (class_target, emidec_records, heart_box, heart_region,
                                    load_case, myops_records, percentile_scale)

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
MANIFEST = "data/emidec_manifest_seed2026.csv"


def describe(records, device: torch.device) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        image, label, spacing = load_case(record, device)
        slices, height, width = image.shape
        sy = float(spacing[0]) if len(spacing) > 0 else 1.0
        sx = float(spacing[1]) if len(spacing) > 1 else 1.0
        sz = float(spacing[2]) if len(spacing) > 2 else float("nan")
        heart = heart_region(label, record.dataset).any(dim=0)
        box = heart_box(heart, 0, (height, width))
        target = class_target(label, record.dataset)
        scaled = percentile_scale(image)
        inside = scaled[target > 0]
        rows.append({
            "dataset": record.dataset,
            "case_id": record.case_id,
            "slices": slices,
            "height_px": height,
            "width_px": width,
            "spacing_y_mm": sy,
            "spacing_x_mm": sx,
            "slice_mm": sz,
            "fov_y_mm": height * sy,
            "fov_x_mm": width * sx,
            "aspect_px": height / width,
            "heart_h_px": box[3] - box[1],
            "heart_w_px": box[2] - box[0],
            "heart_h_mm": (box[3] - box[1]) * sy,
            "heart_w_mm": (box[2] - box[0]) * sx,
            "heart_area_fraction": float(heart.float().mean()),
            "myocardium_voxel_fraction": float((target == 1).float().mean()),
            "scar_voxel_fraction": float((target == 2).float().mean()),
            "intensity_mean_in_heart": float(inside.mean()) if inside.numel() else float("nan"),
            "intensity_std_in_heart": float(inside.std()) if inside.numel() > 1 else float("nan"),
            "intensity_mean_frame": float(scaled.mean()),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs/domain_gap")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    rows = describe(emidec_records(EMIDEC_ROOT, MANIFEST), device)
    rows += describe(myops_records(MYOPS_ROOT), device)
    frame = pd.DataFrame(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "per_case.csv", index=False)

    columns = ["slices", "height_px", "width_px", "spacing_y_mm", "spacing_x_mm", "slice_mm",
               "fov_y_mm", "fov_x_mm", "aspect_px", "heart_h_px", "heart_w_px",
               "heart_h_mm", "heart_w_mm", "heart_area_fraction",
               "myocardium_voxel_fraction", "scar_voxel_fraction",
               "intensity_mean_in_heart", "intensity_std_in_heart", "intensity_mean_frame"]
    summary = frame.groupby("dataset")[columns].agg(["median", "min", "max"])
    summary.to_csv(out / "summary.csv")

    pd.set_option("display.width", 250)
    print("\n== per-cohort medians (min..max)\n")
    for column in columns:
        line = f"{column:28s}"
        for dataset in ("EMIDEC", "MyoPS"):
            sub = frame[frame.dataset == dataset][column]
            line += f"| {dataset}: {sub.median():9.4f} [{sub.min():8.3f}..{sub.max():8.3f}] "
        print(line)

    emidec = frame[frame.dataset == "EMIDEC"]
    myops = frame[frame.dataset == "MyoPS"]
    ratios = {
        "spacing_x_ratio_myops_over_emidec": float(myops.spacing_x_mm.median() /
                                                   emidec.spacing_x_mm.median()),
        "fov_area_ratio": float((myops.fov_x_mm * myops.fov_y_mm).median() /
                                (emidec.fov_x_mm * emidec.fov_y_mm).median()),
        "heart_px_width_ratio": float(myops.heart_w_px.median() / emidec.heart_w_px.median()),
        "heart_mm_width_ratio": float(myops.heart_w_mm.median() / emidec.heart_w_mm.median()),
        "heart_area_fraction_ratio": float(myops.heart_area_fraction.median() /
                                           emidec.heart_area_fraction.median()),
        "aspect_emidec_median": float(emidec.aspect_px.median()),
        "aspect_myops_median": float(myops.aspect_px.median()),
    }
    (out / "ratios.json").write_text(json.dumps(ratios, indent=2), encoding="utf-8")
    print("\n== ratios MyoPS / EMIDEC\n")
    for key, value in ratios.items():
        print(f"  {key:38s} {value:.4f}")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
