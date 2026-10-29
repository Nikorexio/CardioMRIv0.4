"""Stage 1 data audit: how the cohorts differ *after* the pipeline's own preprocessing.

For every training-pool case (manifest roles ``cv`` and ``aux``; test and external sets are not
looked at) the script reproduces the training preprocessing -- a 140-mm window centred on the
ground-truth heart, resampled to 192 px, slice-wise 1-99 percentile scaling inside the window --
and measures:

* window coverage: fraction of the window that lies inside the source image (pre-cropped sets are
  padded with zeros by ``grid_sample``), and the scaled value the padding gets;
* frame coverage of the 360-mm detector frame;
* scaled intensity (median, robust SD) of healthy myocardium, scar and LV blood pool, and the
  contrasts scar-vs-myocardium and blood-vs-myocardium in robust-SD units;
* fraction of negative raw values (PSIR-like signed images).

A montage per dataset (seeded sample, mid-scar or mid-myocardium slice) shows the detector frame
and the ROI with myocardium / scar contours.

    python -I scripts/v4_audit.py [--out outputs/v4/audit]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardiomri_gpu.datasets import (blood_pool, decode_label, heart_region,  # noqa: E402
                                    load_case, manifest_records, percentile_scale)
from cardiomri_gpu.geometry import centred_window, frame_window, mask_centre, resample  # noqa: E402

DATASETS = ("EMIDEC", "MyoPS", "CMR-MULTI-LGE", "ACDC", "Sunnybrook", "CMR-MULTI-CINE")
CINE = ("ACDC", "Sunnybrook", "CMR-MULTI-CINE")
SEED = 2026


def robust(values: torch.Tensor) -> tuple[float, float]:
    if values.numel() < 10:
        return float("nan"), float("nan")
    q = torch.quantile(values.float(), torch.tensor([0.25, 0.5, 0.75]))
    return float(q[1]), float((q[2] - q[0]) / 1.349)


def case_stats(record) -> tuple[dict, dict]:
    image, label, spacing = load_case(record)
    in_plane = (float(spacing[0]), float(spacing[1]))
    heart = heart_region(label, record.dataset)
    cy, cx = mask_centre(heart.any(dim=0))
    window = centred_window(cy, cx, in_plane, 140.0, 192)
    roi_raw = resample(image, window)
    inside = resample(torch.ones_like(image), window) > 0.5
    roi = percentile_scale(roi_raw)
    myo, scar = decode_label(label, record.dataset)
    blood = blood_pool(label, record.dataset)
    w_myo = resample(myo.float(), window, nearest=True) > 0.5
    w_scar = resample(scar.float(), window, nearest=True) > 0.5
    healthy = w_myo & ~w_scar
    row = {"dataset": record.dataset, "case_id": record.case_id, "role": record.split,
           "has_scar": record.has_scar, "window_coverage": float(inside.float().mean()),
           "neg_fraction_raw": float((image < 0).float().mean())}
    frame = frame_window(image.shape[-2:], in_plane, 360.0, 256)
    row["frame_coverage"] = float((resample(torch.ones_like(image), frame) > 0.5).float().mean())
    if (~inside).any():
        row["pad_scaled_median"] = float(roi[~inside].median())
    m_med, m_sd = robust(roi[healthy])
    row.update(myo_med=m_med, myo_sd=m_sd)
    if w_scar.any():
        s_med, _ = robust(roi[w_scar])
        row.update(scar_med=s_med, scar_vs_myo=(s_med - m_med) / max(m_sd, 1e-6))
    if blood is not None:
        w_blood = resample(blood.float(), window, nearest=True) > 0.5
        b_med, _ = robust(roi[w_blood])
        row.update(blood_med=b_med, blood_vs_myo=(b_med - m_med) / max(m_sd, 1e-6))
    # slice for the montage: most scar, else most myocardium
    area = (w_scar if w_scar.any() else w_myo).flatten(1).sum(1)
    k = int(area.argmax())
    full = percentile_scale(resample(image, frame))
    view = {"roi": roi[k].numpy(), "myo": w_myo[k].numpy(), "scar": w_scar[k].numpy(),
            "full": full[k].numpy(), "slice": k}
    return row, view


def montage(views: list[tuple[str, dict]], title: str, path: Path) -> None:
    n = len(views)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4), squeeze=False)
    for j, (name, v) in enumerate(views):
        axes[0, j].imshow(v["full"], cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"{name}\nкадр 360 мм, срез {v['slice']}", fontsize=7)
        axes[1, j].imshow(v["roi"], cmap="gray", vmin=0, vmax=1)
        axes[1, j].contour(v["myo"], levels=[0.5], colors="lime", linewidths=0.6)
        if v["scar"].any():
            axes[1, j].contour(v["scar"], levels=[0.5], colors="red", linewidths=0.6)
        axes[1, j].set_title("ROI 140 мм", fontsize=7)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pick_sample(records, rng) -> set[str]:
    chosen: set[str] = set()
    for dataset in DATASETS:
        group = [r for r in records if r.dataset == dataset]
        with_scar = sorted(r.case_id for r in group if r.has_scar)
        without = sorted(r.case_id for r in group if r.has_scar is False or
                         (r.has_scar is None and dataset not in CINE))
        if dataset in CINE:
            ids = sorted(r.case_id for r in group)
            chosen.update(ids[i] for i in rng.choice(len(ids), 6, replace=False))
            continue
        n_scar = min(len(with_scar), 6 if not without else 4)
        chosen.update(with_scar[i] for i in rng.choice(len(with_scar), n_scar, replace=False))
        if without:
            n_free = min(len(without), 6 - n_scar)
            chosen.update(without[i] for i in rng.choice(len(without), n_free, replace=False))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(ROOT / "data/v4_manifest.csv"))
    parser.add_argument("--out", default=str(ROOT / "outputs/v4/audit"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = manifest_records(args.manifest, roles=("cv", "aux"), datasets=DATASETS)
    sample = pick_sample(records, np.random.default_rng(SEED))
    rows, views = [], {d: [] for d in DATASETS}
    for record in records:
        row, view = case_stats(record)
        row["in_montage"] = record.case_id in sample
        rows.append(row)
        if record.case_id in sample:
            tag = "рубец" if record.has_scar else ("без рубца" if record.has_scar is False else "")
            views[record.dataset].append((f"{record.case_id} {tag}", view))
    table = pd.DataFrame(rows)
    table.to_csv(out / "case_stats.csv", index=False)
    cols = ["window_coverage", "frame_coverage", "neg_fraction_raw", "pad_scaled_median", "myo_med",
            "myo_sd", "scar_med", "scar_vs_myo", "blood_med", "blood_vs_myo"]
    summary = table.groupby("dataset")[cols].median().round(3)
    summary.insert(0, "n", table.groupby("dataset").size())
    summary.to_csv(out / "summary_median.csv")
    print(summary.to_string())
    for dataset, items in views.items():
        if items:
            montage(items, f"{dataset}: случайная выборка пула обучения (seed {SEED})",
                    out / f"montage_{dataset}.png")


if __name__ == "__main__":
    main()
