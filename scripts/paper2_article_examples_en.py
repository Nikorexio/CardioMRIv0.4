"""English-label copy of scripts/v4_article_examples.py for paper 2 (inference only; nothing is chosen or fitted).

Only labels, number format and output paths differ from the original; computation is identical.
Outputs: paper2/figures/figS3_karim_examples.png, figS4_p035_uncertainty.png, examples_summary.json.


* Fig. 4 analogue -- EMIDEC test ``Case_P035`` (the patient and slice of the v0.3.2 article figure), scar after the
  L2 filter: LGE | reference | ``v1_ens`` | ``v4_ens15`` | u of ``v1_ens`` (old loss) | u of ``edl_ens3`` (stage 7c).
* Fig. 5 analogue -- Karim (external, zero-shot) ``p5`` / ``p13`` / ``p15``, slice with the largest reference
  myocardium, raw thresholded masks (as the article figure): LGE | reference | ``v1_ens`` | ``v4_ens15`` | u ``edl_ens3``.

Systems exactly as in the test openings (``v4_open_test.py`` / ``v4_open_test_ens.py``): v1_ens -- its own detector,
pad ``zeros``, L2 of v0.3.2; v4_ens15 -- detector v2, pad ``masked``, 15 cascades, L2 fitted on the ens3 OOF
components.  The test sets were already opened for these configurations; the figure changes nothing.

    python -I scripts/paper2_article_examples_en.py   (from the project root, GPU environment)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import load_case, set_pad_mode  # noqa: E402
from cardiomri_gpu.inference import predict_cascade  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402
from v4_open_test import V032, cohorts, fitted_filter as v1_filter, apply_filter, load_cascades, load_crop  # noqa: E402
from v4_open_test_ens import fitted_filter as ens_filter, system as ens15_system  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = ROOT / "paper2/figures"
SEEDS = (2026, 2027, 2028)
BLUE, ORANGE = "#2a78d6", "#eb6834"
FIG4_CASE, FIG4_SLICE = "Case_P035", 1
KARIM_CASES = ("karim_p5", "karim_p13", "karim_p15")


def num(x: float) -> str:
    return f"{x:.3f}"


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def edl_cascades(config, device) -> list[dict]:
    out = []
    for seed in SEEDS:
        for fold in range(5):
            nets = load_fold(V4 / f"cv_edl_s{seed}", fold, config, device)
            out.append({"myo": nets["myo"], "scar": nets["scar"]})
    return out


@torch.no_grad()
def run_system(name, spec, record, geometry, device):
    set_pad_mode(spec["pad"])
    patient, rows, masks = describe_case(record, {"crop": spec["detector"]}, spec["thresholds"], geometry, device,
                                         cascades=spec["cascades"], return_masks=True)
    comp = pd.DataFrame(rows)
    keep = spec["keep"](comp) if len(comp) else np.zeros(0, bool)
    kept = [int(c) for c, k in zip(comp.get("component", []), keep) if k]
    centre = (patient["roi_centre_y"], patient["roi_centre_x"])
    return {"raw": masks["labels"] > 0, "l2": np.isin(masks["labels"], kept), "myo": masks["myocardium"],
            "gt": masks["gt_scar"], "gt_myo": masks["gt_myocardium"], "centre": centre,
            "spacing": masks["spacing"]}


@torch.no_grad()
def uncertainty(cascades, pad, record, centre, geometry, device) -> np.ndarray:
    set_pad_mode(pad)
    image, _, spacing = load_case(record, device)
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    pred = predict_cascade(image, spacing, cascades, centre, geometry["roi_extent_mm"], geometry["roi_size"],
                           geometry["percentile"])
    return pred.uncertainty.permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def lge(record, device) -> np.ndarray:
    set_pad_mode("masked")
    image, _, _ = load_case(record, device)
    return image.permute(1, 2, 0).cpu().numpy()


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "savefig.dpi": 300, "savefig.bbox": "tight"})
    OUT.mkdir(parents=True, exist_ok=True)
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    device = torch.device("cuda")
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}
    v1_cascades, v1_thr = load_cascades(V032 / "cv_freq", config, device)
    v1_fit = v1_filter(("v1",))
    ens = ens15_system(config, device)
    ens_comps, ens_choice = ens_filter()
    systems = {
        "v1_ens": {"pad": "zeros", "cascades": v1_cascades, "thresholds": v1_thr,
                   "detector": [load_crop(V032 / "cv" / f"fold_{k}" / "models" / "crop.pt", config, device)
                                for k in range(5)],
                   "keep": lambda c: apply_filter(v1_fit, c)},
        "v4_ens15": {"pad": "masked", "cascades": ens["cascades"], "thresholds": ens["thresholds"],
                     "detector": ens["detector"],
                     "keep": lambda c: sc.fit_predict("l2", ens_comps, c, ens_choice["C"]) >= ens_choice["t"]},
    }
    edl = edl_cascades(config, device)
    records = {r.case_id: r for group in cohorts().values() for r in group}
    summary = {}

    # ---------------- Fig. 4 analogue
    record = records[FIG4_CASE]
    res = {n: run_system(n, s, record, geometry, device) for n, s in systems.items()}
    u_v1 = uncertainty(v1_cascades, "zeros", record, res["v1_ens"]["centre"], geometry, device)
    u_edl = uncertainty(edl, "masked", record, res["v4_ens15"]["centre"], geometry, device)
    raw = lge(record, device)
    gt, gt_myo = res["v4_ens15"]["gt"], res["v4_ens15"]["gt_myo"]
    summary[FIG4_CASE] = {n: {"dice_myo": dice(r["myo"], gt_myo), "dice_scar_l2": dice(r["l2"], gt),
                              "dice_scar_raw": dice(r["raw"], gt)} for n, r in res.items()}
    s = FIG4_SLICE
    sp = res["v1_ens"]["spacing"]
    cy, cx = (int(round(v)) for v in res["v1_ens"]["centre"])
    hy, hx = int(round(50 / sp[0])), int(round(50 / sp[1]))
    ys, xs = slice(max(cy - hy, 0), cy + hy), slice(max(cx - hx, 0), cx + hx)
    img = raw[ys, xs, s]
    lo, hi = np.percentile(img, (1, 99))
    titles = ("(a) LGE slice", "(b) reference", "(c) v1_ens (v0.3.2)", "(d) v4_ens15 (v0.4)", "(e) u, v1_ens",
              "(f) u, edl_ens3")
    fig, axes = plt.subplots(1, 6, figsize=(11.0, 2.3))
    panels = ((gt_myo, gt), (res["v1_ens"]["myo"], res["v1_ens"]["l2"]), (res["v4_ens15"]["myo"], res["v4_ens15"]["l2"]))
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    for ax in axes[:4]:
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    for ax, (m_myo, m_scar) in zip(axes[1:4], panels):
        ax.contour(m_myo[ys, xs, s].astype(float), levels=[0.5], colors=[BLUE], linewidths=1.0)
        ax.imshow(np.ma.masked_where(~m_scar[ys, xs, s], np.ones_like(img)),
                  cmap=matplotlib.colors.ListedColormap([ORANGE]), alpha=0.55, interpolation="nearest")
    for ax, u in zip(axes[4:], (u_v1, u_edl)):
        shown = ax.imshow(u[ys, xs, s], cmap="viridis", vmin=0, vmax=float(np.percentile(u[ys, xs, s], 99.5)))
        ax.contour(gt[ys, xs, s].astype(float), levels=[0.5], colors=["white"], linewidths=0.6)
        bar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
        bar.ax.tick_params(labelsize=6)
    for ax, name in zip(axes[2:4], ("v1_ens", "v4_ens15")):
        d = summary[FIG4_CASE][name]
        ax.text(0.02, 0.02, f"Dice: myocardium {num(d['dice_myo'])}\nscar {num(d['dice_scar_l2'])}",
                transform=ax.transAxes, color="white", fontsize=6, va="bottom")
    fig.savefig(OUT / "figS4_p035_uncertainty.png")
    plt.close(fig)

    # ---------------- Fig. 5 analogue (Karim, raw thresholded masks)
    fig, axes = plt.subplots(len(KARIM_CASES), 5, figsize=(10.0, 2.2 * len(KARIM_CASES)))
    titles = ("(a) LGE slice", "(b) reference", "(c) v1_ens (v0.3.2)", "(d) v4_ens15 (v0.4)", "(e) u, edl_ens3")
    for row, case_id in zip(axes, KARIM_CASES):
        record = records[case_id]
        res = {n: run_system(n, s, record, geometry, device) for n, s in systems.items()}
        u_edl = uncertainty(edl, "masked", record, res["v4_ens15"]["centre"], geometry, device)
        raw = lge(record, device)
        gt, gt_myo = res["v4_ens15"]["gt"], res["v4_ens15"]["gt_myo"]
        summary[case_id] = {n: {"dice_myo": dice(r["myo"], gt_myo), "dice_scar_raw": dice(r["raw"], gt),
                                "dice_scar_l2": dice(r["l2"], gt)} for n, r in res.items()}
        s = int(np.argmax(gt_myo.sum(axis=(0, 1))))
        sp = res["v4_ens15"]["spacing"]
        yy, xx = np.nonzero(gt_myo.any(axis=2))
        cy, cx = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
        hy, hx = int(60 / sp[0]), int(60 / sp[1])
        ys, xs = slice(max(cy - hy, 0), cy + hy), slice(max(cx - hx, 0), cx + hx)
        img = raw[ys, xs, s]
        lo, hi = np.percentile(img, (1, 99))
        for ax in row[:4]:
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        row[0].text(-0.06, 0.5, f"{case_id.replace('karim_', '')}, slice {s}", rotation=90,
                    transform=row[0].transAxes, ha="right", va="center", fontsize=8)
        for name, mark in (("v1_ens", "+"), ("v4_ens15", "x")):
            c = res[name]["centre"]
            row[0].plot([c[1] - xs.start], [c[0] - ys.start], mark, color="yellow", ms=7)
        for ax, (m_myo, m_scar) in zip(row[1:4], ((gt_myo, gt), (res["v1_ens"]["myo"], res["v1_ens"]["raw"]),
                                                  (res["v4_ens15"]["myo"], res["v4_ens15"]["raw"]))):
            m = m_myo[ys, xs, s].astype(float)
            if m.any():
                ax.contour(m, levels=[0.5], colors=[BLUE], linewidths=0.8)
            ax.imshow(np.ma.masked_where(~m_scar[ys, xs, s], np.ones_like(img)),
                      cmap=matplotlib.colors.ListedColormap([ORANGE]), alpha=0.55)
        for ax, name in zip(row[2:4], ("v1_ens", "v4_ens15")):
            d = summary[case_id][name]
            ax.text(0.02, 0.02, f"myocardium Dice {num(d['dice_myo'])}", transform=ax.transAxes,
                    color="white", fontsize=6, va="bottom")
        shown = row[4].imshow(u_edl[ys, xs, s], cmap="viridis", vmin=0,
                              vmax=float(np.percentile(u_edl[ys, xs, s], 99.5)))
        fig.colorbar(shown, ax=row[4], fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
        for ax in row:
            ax.axis("off")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=8)
    fig.savefig(OUT / "figS3_karim_examples.png")
    plt.close(fig)
    (OUT / "examples_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
