"""Stage 10b: RV insertion points -- data, reference points from labels, blinded calibration of the AI annotation.

Pre-registration: JOURNAL.md, "этап 10b — точки прикрепления ПЖ; ПРЕДРЕГИСТРАЦИЯ".

``calib-render``  40 development slices (folds 0-3: 20 MyoPS, 20 CMR-MULTI LGE; middle slice with RV contact, seed
                  2026) drawn as the whole ROI grid (140 mm / 192 px) with a coordinate grid
                  (ROI pixels) -> ``outputs/v4/rv_points/calib/calib_XX.png``.  The reference points go to
                  ``calib_reference.json`` (not shown to the annotator).
``calib-score``   angular error of ``calib_annotations.csv`` (id, y1, x1, y2, x2 in ROI pixels) against the reference.

    python -I scripts/v4_rv_points.py calib-render
    python -I scripts/v4_rv_points.py calib-score
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import rv_insertion as rvi  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import decode_label, load_case, manifest_records, set_pad_mode, window_scale  # noqa: E402
from cardiomri_gpu.geometry import centred_window, resample  # noqa: E402
from v4_cv import MANIFEST  # noqa: E402

OUT = ROOT / "outputs/v4/rv_points"
ROI_MM, ROI_PX = 140.0, 192
PIXEL_MM = ROI_MM / ROI_PX
LOCKBOX_FOLD = 4
RV_CODES = {"MYOPS": (600,), "CMR-MULTI-LGE": (4,), "ACDC": (1,), "CMR-MULTI-CINE": (1,)}
CROP = (0, 192)                # the whole ROI is shown (the RV must be visible)
SCALE = 5


def rv_mask(label: torch.Tensor, dataset: str) -> torch.Tensor:
    codes = RV_CODES[dataset.upper()]
    rounded = label.round()
    out = torch.zeros_like(rounded, dtype=torch.bool)
    for c in codes:
        out |= rounded == c
    return out


def roi_case(record, centre=None):
    """ROI image, LV myocardium and RV cavity on the ROI grid ((S, 192, 192) each) and the window."""
    set_pad_mode("masked")
    image, label, spacing = load_case(record, "cpu")
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    myo, _ = decode_label(label, record.dataset)
    rv = rv_mask(label, record.dataset)
    if centre is None:
        ys, xs = torch.nonzero(myo.any(dim=0), as_tuple=True)
        centre = (float(ys.float().mean()), float(xs.float().mean()))
    window = centred_window(centre[0], centre[1], spacing[:2], ROI_MM, ROI_PX)
    img = window_scale(image, window)
    myo_r = resample(myo.float(), window, nearest=True) > 0.5
    rv_r = resample(rv.float(), window, nearest=True) > 0.5
    return img.numpy(), myo_r.numpy(), rv_r.numpy(), window


def reference(myo: np.ndarray, rv: np.ndarray) -> list:
    return [rvi.insertion_points(myo[s], rv[s], PIXEL_MM) for s in range(myo.shape[0])]


def lge_records(folds) -> list:
    return [r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("MyoPS", "CMR-MULTI-LGE"))
            if int(r.fold) in folds]


def command_calib_render(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = OUT / "calib"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    dev = lge_records((0, 1, 2, 3))
    myops = sorted([r for r in dev if r.dataset == "MyoPS"], key=lambda r: r.case_id)
    cmr = sorted([r for r in dev if r.dataset == "CMR-MULTI-LGE"], key=lambda r: r.case_id)
    chosen = myops[:20] + [cmr[i] for i in sorted(rng.choice(len(cmr), size=20, replace=False))]
    order = rng.permutation(len(chosen))                  # mixed order: the annotator does not see the dataset
    meta, ref = [], []
    for k, idx in enumerate(order):
        record = chosen[idx]
        img, myo, rv, _ = roi_case(record)
        pts = reference(myo, rv)
        with_contact = [s for s, p in enumerate(pts) if p is not None]
        if not with_contact:
            continue
        s = with_contact[len(with_contact) // 2]
        p = pts[s]
        sid = f"calib_{k:02d}"
        meta.append({"id": sid, "case_id": record.case_id, "dataset": record.dataset, "slice": s})
        ref.append({"id": sid, "centre": p.centre, "angles_deg": p.angles_deg, "points_yx": p.points_yx,
                    "arc_deg": p.arc_deg})
        a, b = CROP
        crop = img[s, a:b, a:b]
        lo, hi = np.percentile(crop, (1, 99.5))
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi, extent=(a - 0.5, b - 0.5, b - 0.5, a - 0.5),
                  interpolation="bilinear")
        for t in range(a, b + 1, 16):
            ax.axhline(t - 0.5, color="yellow", lw=0.3, alpha=0.5)
            ax.axvline(t - 0.5, color="yellow", lw=0.3, alpha=0.5)
        ax.set_xticks(range(a, b + 1, 16))
        ax.set_yticks(range(a, b + 1, 16))
        ax.tick_params(labelsize=7)
        ax.set_title(sid, fontsize=9)
        fig.savefig(folder / f"{sid}.png", dpi=90, bbox_inches="tight")
        plt.close(fig)
    atomic_write_json(meta, folder / "calib_meta.json")
    atomic_write_json(ref, folder / "calib_reference.json")
    template = folder / "calib_annotations.csv"
    if not template.exists():
        template.write_text("id,y1,x1,y2,x2\n", encoding="utf-8")
    print(f"{len(meta)} slices rendered -> {folder}")


@torch.no_grad()
def predicted_myo(img: np.ndarray, fold: int, config, device) -> np.ndarray:
    """MyoSegNet of ``cv_nocmr_s2026/fold_k`` on the ROI image, thresholded at the fold threshold."""
    from v4_scar_filter import load_fold
    run = ROOT / "outputs/v4/cv_nocmr_s2026"
    net = load_fold(run, fold, config, device)["myo"]
    thr = json.loads((run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))["myo"]
    x = torch.from_numpy(img).float().unsqueeze(1).to(device)
    p = torch.softmax(net(x).float(), dim=1)[:, 1]
    return (p >= thr).cpu().numpy()


def render(img2d: np.ndarray, sid: str, path: Path, myo2d: np.ndarray | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, b = CROP
    crop = img2d[a:b, a:b]
    lo, hi = np.percentile(crop, (1, 99.5))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi, extent=(a - 0.5, b - 0.5, b - 0.5, a - 0.5),
              interpolation="bilinear")
    if myo2d is not None and myo2d.any():
        ax.contour(np.arange(a, b), np.arange(a, b), myo2d[a:b, a:b].astype(float), levels=[0.5],
                   colors=["cyan"], linewidths=0.7)
    for t in range(a, b + 1, 16):
        ax.axhline(t - 0.5, color="yellow", lw=0.3, alpha=0.5)
        ax.axvline(t - 0.5, color="yellow", lw=0.3, alpha=0.5)
    ax.set_xticks(range(a, b + 1, 16))
    ax.set_yticks(range(a, b + 1, 16))
    ax.tick_params(labelsize=7)
    ax.set_title(sid, fontsize=9)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def command_calib2_render(args) -> None:
    """Protocol v2: 30 new development slices, predicted LV myocardium contour drawn (JOURNAL, поправка v2)."""
    from cardiomri_gpu.config import load_config
    from cardiomri_gpu.coupling import set_coupling
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    device = torch.device("cuda")
    folder = OUT / "calib2"
    folder.mkdir(parents=True, exist_ok=True)
    used = {(m["case_id"], m["slice"]) for m in json.loads((OUT / "calib" / "calib_meta.json").read_text("utf-8"))}
    used_cases = {c for c, _ in used}
    rng = np.random.default_rng(2027)
    dev = lge_records((0, 1, 2, 3))
    myops = sorted([r for r in dev if r.dataset == "MyoPS"], key=lambda r: r.case_id)
    cmr = sorted([r for r in dev if r.dataset == "CMR-MULTI-LGE"], key=lambda r: r.case_id)
    cmr_new = [r for r in cmr if r.case_id not in used_cases]
    cmr_old = [r for r in cmr if r.case_id in used_cases]
    chosen = ([myops[i] for i in sorted(rng.choice(len(myops), 15, replace=False))] + cmr_new[:8]
              + [cmr_old[i] for i in sorted(rng.choice(len(cmr_old), 15 - min(8, len(cmr_new)), replace=False))])
    order = rng.permutation(len(chosen))
    meta, ref = [], []
    for k, idx in enumerate(order):
        record = chosen[idx]
        img, myo, rv, _ = roi_case(record)
        pts = reference(myo, rv)
        with_contact = [s for s, p in enumerate(pts) if p is not None]
        if not with_contact:
            continue
        candidates = [with_contact[len(with_contact) // 3], with_contact[(2 * len(with_contact)) // 3],
                      with_contact[len(with_contact) // 2]]
        s = next((c for c in candidates if (record.case_id, c) not in used), None)
        if s is None:
            continue
        p = pts[s]
        sid = f"calib2_{k:02d}"
        pred = predicted_myo(img, int(record.fold), config, device)
        meta.append({"id": sid, "case_id": record.case_id, "dataset": record.dataset, "slice": s})
        ref.append({"id": sid, "centre": p.centre, "angles_deg": p.angles_deg, "points_yx": p.points_yx,
                    "arc_deg": p.arc_deg})
        render(img[s], sid, folder / f"{sid}.png", pred[s])
    atomic_write_json(meta, folder / "calib_meta.json")
    atomic_write_json(ref, folder / "calib_reference.json")
    template = folder / "calib_annotations.csv"
    if not template.exists():
        template.write_text("id,y1,x1,y2,x2\n", encoding="utf-8")
    print(f"{len(meta)} slices rendered -> {folder}")


def command_calib_score(args) -> None:
    folder = OUT / args.folder
    ref = {r["id"]: r for r in json.loads((folder / "calib_reference.json").read_text(encoding="utf-8"))}
    meta = {m["id"]: m for m in json.loads((folder / "calib_meta.json").read_text(encoding="utf-8"))}
    ann = pd.read_csv(folder / "calib_annotations.csv", dtype={"y1": str})
    skipped = ann[ann.y1.astype(str).str.strip().str.lower() == "skip"]
    ann = ann.drop(skipped.index).astype({"y1": float, "x1": float, "y2": float, "x2": float})
    rows = []
    for r in ann.itertuples():
        g = ref[r.id]
        cy, cx = g["centre"]
        mine = [math.degrees(math.atan2(y - cy, x - cx)) % 360 for y, x in ((r.y1, r.x1), (r.y2, r.x2))]
        gt = g["angles_deg"]
        straight = (rvi.angular_difference(mine[0], gt[0]), rvi.angular_difference(mine[1], gt[1]))
        swapped = (rvi.angular_difference(mine[1], gt[0]), rvi.angular_difference(mine[0], gt[1]))
        err = min(straight, swapped, key=sum)
        rows.append({"id": r.id, **meta[r.id], "err1": err[0], "err2": err[1], "arc_deg": g["arc_deg"]})
    f = pd.DataFrame(rows)
    errs = np.concatenate([f.err1, f.err2])
    both30 = float(((f.err1 <= 30) & (f.err2 <= 30)).mean())
    report = {"slices": int(len(f)), "skipped": int(len(skipped)),
              "skip_rate": round(len(skipped) / max(1, len(skipped) + len(f)), 3),
              "both_le30_fraction": round(both30, 3), "median_deg": round(float(np.median(errs)), 1),
              "mean_deg": round(float(errs.mean()), 1), "le15": round(float((errs <= 15).mean()), 3),
              "le30": round(float((errs <= 30).mean()), 3),
              "per_dataset": {ds: round(float(np.median(np.concatenate([g.err1, g.err2]))), 1)
                              for ds, g in f.groupby("dataset")},
              "gate_B_median_le_20": bool(np.median(errs) <= 20),
              "gate_v2": bool(np.median(errs) <= 20 and both30 >= 0.65
                              and len(skipped) / max(1, len(skipped) + len(f)) <= 0.40)}
    f.to_csv(folder / "calib_scores.csv", index=False)
    atomic_write_json(report, folder / "calib_report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("calib-render")
    sub.add_parser("calib2-render")
    score = sub.add_parser("calib-score")
    score.add_argument("--folder", default="calib")
    args = parser.parse_args()
    {"calib-render": command_calib_render, "calib2-render": command_calib2_render,
     "calib-score": command_calib_score}[args.command](args)


if __name__ == "__main__":
    main()
