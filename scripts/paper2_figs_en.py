"""English figures for paper 2 (CardioMRI v0.4). Read-only use of outputs/v4; nothing is recomputed.

    python -I scripts/paper2_figs_en.py     (from the project root; writes paper2/figures/*.pdf, *.png)
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

SRC = Path(__file__).resolve().parents[1] / "outputs/v4"
OUT = Path(__file__).resolve().parents[1] / "paper2/figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#9aa0a6", "#1f2328", "#5b6068"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GREY, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
f3 = lambda x: f"{x:+.3f}".replace("-", "\u2212")


def panel(ax, letter, x=-0.14):
    ax.text(x, 1.04, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.2, 2.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.axis("off")
boxes = [
    (0.5, 21, 12, 13, "LGE stack\n(2D short-axis\nslices)"),
    (15, 21, 16, 13, "ROI detector v2\n360 mm frame;\n6 datasets,\npre-crop aug."),
    (33.5, 21, 18, 13, "MyoSegNet\n140 mm ROI,\n0.729 mm grid,\n2D U-Net + CBAM"),
    (54, 21, 21, 13, "ScarSegNet\ninput: LGE, p_myo,\ndistance; Dirichlet\nhead (m, u) + PDE layer"),
    (77.5, 21, 22, 13, "threshold on m_scar,\n3D components,\nL2 logistic filter\n(5 features)"),
    (0.5, 2, 50, 10, "seed ensemble (v4_ens15): 5 folds \u00d7 3 seeds = 15 cascades;\n"
                     "maps averaged before thresholding"),
    (54, 2, 21, 10, "RV insertion-point\nmodel \u2192 16 AHA\nsegments"),
    (77.5, 2, 22, 10, "clinical outputs: scar\nvolume, %LV, AHA\ntransmurality, viability"),
]
for x, y, w, h, t in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="#f3f4f6", ec=INK2, lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.4, color=INK)
arrow = dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8)
for x0, x1 in [(13.0, 14.6), (31.4, 33.1), (51.9, 53.6), (75.4, 77.1)]:
    ax.annotate("", xy=(x1, 27.5), xytext=(x0, 27.5), arrowprops=arrow)
ax.annotate("", xy=(88.5, 12.6), xytext=(88.5, 20.6), arrowprops=arrow)
for xv in (23, 42.5):
    ax.plot([xv, xv], [12.4, 20.6], color=INK2, lw=0.8, ls="--")
ax.annotate("", xy=(77.1, 7), xytext=(75.4, 7), arrowprops=arrow)
save(fig, "fig1_pipeline")

# ------------------------------------------------------------------ Fig 2: residual error and annotation consistency
er = json.load(open(SRC / "error_audit/report.json"))
gz = list(csv.DictReader(open(SRC / "grey_zone/patients.csv")))
gzr = json.load(open(SRC / "grey_zone/report.json"))
fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(2, 3, height_ratios=[0.85, 1], hspace=0.95, wspace=0.45)
ax = fig.add_subplot(gs[0, :2])
groups = [("EMIDEC + MyoPS (79)", er["decomposition_raw"]),
          ("EMIDEC (54)", er["per_dataset"]["EMIDEC"]["decomposition"]),
          ("MyoPS (25)", er["per_dataset"]["MyoPS"]["decomposition"])]
cats = [("excess at a detected lesion", lambda d: d["fp_excess"], ORANGE),
        ("false components", lambda d: d["fp_false_comp"], "#f3b08f"),
        ("deficit at a detected lesion", lambda d: d["fn_partial_in"] + d["fn_partial_out"], BLUE),
        ("missed lesions", lambda d: d["fn_missed_in"] + d["fn_missed_out"], "#9cc3ee")]
for gi, (g, d) in enumerate(groups):
    left = 0
    for name, f, col in cats:
        v = f(d)
        ax.barh(gi, v, left=left, color=col, label=name if gi == 0 else None, height=0.6)
        if v > 0.03:
            ax.text(left + v / 2, gi, f"{v:.3f}", ha="center", va="center", fontsize=6.3, color="white")
        left += v
    ax.text(left + 0.005, gi, f"1 \u2212 Dice = {d['one_minus_dice']:.3f}", va="center", fontsize=6.5, color=INK2)
ax.set_yticks(range(3), [g for g, _ in groups], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 0.55)
ax.set_xlabel("contribution to 1 \u2212 scar Dice (infarct patients, ens3, no filter)")
ax.legend(frameon=False, fontsize=6.3, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.33))
panel(ax, "a", -0.24)
ax = fig.add_subplot(gs[0, 2])
t = er["by_gt_volume_tertile"]
vals = [t[k]["dice"] for k in ("small", "mid", "large")]
vol = [t[k]["volume_ml_median"] for k in ("small", "mid", "large")]
ax.bar(range(3), vals, color=[GREY, BLUE, BLUE], width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(range(3), [f"{n}\n{m:.1f} ml" for n, m in zip(["small", "mid", "large"], vol)], fontsize=6.5)
ax.set_ylim(0, 0.8)
ax.set_ylabel("scar Dice")
ax.set_title("by reference scar-volume tertile\n(median volume)", fontsize=7.2)
panel(ax, "b", -0.3)
ax = fig.add_subplot(gs[1, 0])
for ds, col in [("EMIDEC", BLUE), ("MyoPS", ORANGE)]:
    pts = [(float(r["P"]), float(r["excess_share"])) for r in gz if r["dataset"] == ds and r["P"] not in ("", "nan")]
    ax.scatter([p for p, _ in pts], [e for _, e in pts], s=8, color=col, alpha=0.85, label=ds, lw=0)
ax.set_xlabel("signed contour offset P, px\n(> 0: narrower, < 0: wider than\nimage-alike regions of other patients)")
ax.set_ylabel("excess share of the error")
ax.text(0.02, 0.97, "\u03c1 = +0.53 [+0.32; +0.70]", transform=ax.transAxes, fontsize=6.5, va="top")
ax.legend(frameon=False, fontsize=6.3, loc="lower right")
panel(ax, "c", -0.3)
ax = fig.add_subplot(gs[1, 1])
for ds, col in [("EMIDEC", BLUE), ("MyoPS", ORANGE)]:
    pts = [(float(r["expert_incl_grey"]), float(r["model_incl_grey"])) for r in gz if r["dataset"] == ds
           and r["expert_incl_grey"] not in ("", "nan") and r["model_incl_grey"] not in ("", "nan")]
    ax.scatter([p for p, _ in pts], [e for _, e in pts], s=8, color=col, alpha=0.85, lw=0)
ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("grey-zone inclusion, expert")
ax.set_ylabel("grey-zone inclusion, model")
ax.text(0.02, 0.97, "\u03c1 = 0.33", transform=ax.transAxes, fontsize=6.5, va="top")
panel(ax, "d", -0.3)
ax = fig.add_subplot(gs[1, 2])
comp = gzr["excess_composition_pooled"]
vals = [comp["lt2"], comp["2to3"], comp["3to5"], comp["ge5"]]
ax.bar(range(4), vals, color=[GREY, BLUE, BLUE, BLUE], width=0.65)
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v * 100:.0f}%", ha="center", fontsize=6.5)
ax.set_xticks(range(4), ["< 2", "2\u20133", "3\u20135", "\u2265 5"])
ax.set_xlabel("excess-voxel intensity z\n(SD of remote myocardium)")
ax.set_ylabel("share of excess voxels")
ax.set_ylim(0, 0.42)
panel(ax, "e", -0.3)
save(fig, "fig2_error_annotation")

# ------------------------------------------------------------------ Fig 3: controlled label noise (11h-2)
amb = json.load(open(SRC / "ambiguity_params2/report.json"))
sig = [0, 1.46, 2.9]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
for loss, col, lab in [("std", ORANGE, "baseline loss (full KL)"), ("edl", BLUE, "corrected evidential loss")]:
    m = amb[loss]["means"]
    keys = ["0", "ls2", "ls4"]
    axes[0].plot(sig, [m[q]["width"] for q in keys], "o-", color=col, ms=3.5, label=lab)
    axes[1].plot(sig, [m[q]["u_given_m"] for q in keys], "o-", color=col, ms=3.5)
    axes[2].plot(sig, [m[q]["dice"] for q in keys], "o-", color=col, ms=3.5)
for ax, yl, letter in [(axes[0], "m transition width\n(px per contour px)", "a"), (axes[1], "u at given m", "b"),
                       (axes[2], "scar Dice vs clean labels", "c")]:
    ax.set_xticks(sig, ["0", "1.46", "2.9"])
    ax.set_xlabel("contour-shift SD in labels, mm")
    ax.set_ylabel(yl)
    panel(ax, letter, -0.3)
axes[1].set_ylim(0, 0.35)
axes[0].legend(frameon=False, fontsize=6.3, loc="center left", bbox_to_anchor=(0, 0.5))
fig.tight_layout()
save(fig, "fig3_label_noise")

# ------------------------------------------------------------------ Fig 4: clinical outputs
# patients.csv (local) also holds EMIDEC clinical columns; patients_public.csv is the same file without them (in git)
_sv = SRC / "scar_volume/patients.csv"
sv = list(csv.DictReader(open(_sv if _sv.exists() else SRC / "scar_volume/patients_public.csv")))
gt = np.array([float(r["scar_ml_gt"]) for r in sv])
pr = np.array([float(r["scar_ml_pred"]) for r in sv])
ds = [r["dataset"] for r in sv]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
mean, diff = (gt + pr) / 2, pr - gt
bias, sd = diff.mean(), diff.std(ddof=1)
for name, col in [("EMIDEC", BLUE), ("MyoPS", ORANGE)]:
    msk = np.array([d == name for d in ds])
    ax.scatter(mean[msk], diff[msk], s=8, color=col, alpha=0.85, lw=0, label=name)
for yv, ls in [(bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")]:
    ax.axhline(yv, color=INK2, lw=0.8, ls=ls)
ax.text(92, bias + 1, f"bias {bias:+.1f} ml", fontsize=6.3, ha="right", color=INK2)
ax.text(92, bias + 1.96 * sd + 1, f"+1.96 SD: {bias + 1.96 * sd:.1f}", fontsize=6.3, ha="right", color=INK2)
ax.text(92, bias - 1.96 * sd - 4, f"\u22121.96 SD: {bias - 1.96 * sd:.1f}", fontsize=6.3, ha="right", color=INK2)
ax.set_xlabel("mean of model and expert, ml")
ax.set_ylabel("model \u2212 expert, ml")
ax.set_title("scar volume (out-of-fold, 105; ICC 0.865)", fontsize=7.5)
ax.legend(frameon=False, fontsize=6.3, loc="upper left")
panel(ax, "a")
k = json.load(open(SRC / "review_checks/kappa10c.json"))
cm = np.array(k["confusion_ref_rows_pred_cols"], float)
rown = cm / cm.sum(1, keepdims=True)
ax = axes[1]
ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
lab = ["0", "1\u201325", "26\u201350", "51\u201375", "76\u2013100"]
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=6.5,
                color="white" if rown[i, j] > 0.55 else INK)
ax.set_xticks(range(5), lab, fontsize=6.5)
ax.set_yticks(range(5), lab, fontsize=6.5)
ax.set_xlabel("model transmurality, %")
ax.set_ylabel("expert transmurality, %")
ax.set_title("AHA segments (1670; weighted \u03ba = 0.745)", fontsize=7.5)
ax.spines[:].set_visible(False)
panel(ax, "b")
fig.tight_layout()
save(fig, "fig4_clinical")

# ------------------------------------------------------------------ Fig S1: detector
rows = list(csv.DictReader(open(SRC / "detector/summary_probe.csv")))
order = [("oof", "EMIDEC", "EMIDEC"), ("oof", "MyoPS", "MyoPS"), ("oof", "CMR-MULTI-LGE", "CMR-\nMULTI\nLGE"),
         ("oof", "ACDC", "ACDC"), ("oof", "Sunnybrook", "Sunny-\nbrook"), ("oof", "CMR-MULTI-CINE", "CMR-\nMULTI\ncine"),
         ("karim", "CLASSES", "Karim\n(external)")]
get = {(r["cohort"], r["dataset"], r["detector"]): r for r in rows}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
x = np.arange(len(order))
w = 0.38
for kk, (det, col, lab) in enumerate([("v1", ORANGE, "detector v1 (v0.3.2)"), ("v2", BLUE, "detector v2 (v0.4)")]):
    frac = [int(get[(co, d, det)]["gross"]) / int(get[(co, d, det)]["n"]) * 100 for co, d, _ in order]
    cnt = [f'{get[(co, d, det)]["gross"]}/{get[(co, d, det)]["n"]}' for co, d, _ in order]
    axes[0].bar(x + (kk - 0.5) * w, frac, w, color=col, label=lab)
    for xi, fr, tt in zip(x + (kk - 0.5) * w, frac, cnt):
        axes[0].text(xi, fr + 1.5, tt, ha="center", va="bottom", fontsize=5.6, color=INK2, rotation=90)
    med = [float(get[(co, d, det)]["median_mm"]) for co, d, _ in order]
    p90 = [float(get[(co, d, det)]["p90_mm"]) for co, d, _ in order]
    xs = x + (kk - 0.5) * 0.25
    axes[1].vlines(xs, med, p90, color=col, lw=1.3)
    axes[1].plot(xs, med, "o", color=col, ms=3.5, label=lab)
for ax in axes:
    ax.set_xticks(x, [o[2] for o in order], fontsize=6.5)
axes[0].set_ylabel("gross ROI-centre failures (> 20 mm), %")
axes[0].set_ylim(0, 105)
axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
axes[1].set_yscale("log")
axes[1].set_yticks([1, 2, 5, 10, 20, 50, 100, 200], ["1", "2", "5", "10", "20", "50", "100", "200"])
axes[1].axhline(20, color=GREY, lw=0.8, ls="--")
axes[1].set_ylabel("ROI-centre error, mm\n(dot: median; bar: to 90th percentile)")
panel(axes[0], "a")
panel(axes[1], "b")
fig.tight_layout()
save(fig, "figS1_detector")

# ------------------------------------------------------------------ Fig S2: forest plot
A = [("Seed ensemble, 3 seeds (5f)", 0.024, 0.017, 0.031, True),
     ("Adding CMR-MULTI to training (ablation)", -0.006, -0.024, 0.010, False),
     ("K1: no myocardium channel (5a)", -0.023, -0.042, -0.003, False),
     ("K2: cross-fitted myocardium channel (5a)", -0.007, -0.024, 0.011, False),
     ("K3: channel dilated by 3.6 mm (5a)", -0.0004, -0.010, 0.009, False),
     ("DARTS architecture (5b)", -0.004, -0.022, 0.010, False),
     ("Random architecture, same space (5b)", 0.002, -0.008, 0.010, False),
     ("Nested-CV thresholds (5c)", 0.002, -0.004, 0.008, False),
     ("Pseudo-labels selected by u (5d)", -0.017, -0.033, -0.004, False),
     ("Pseudo-labels, no selection (5d)", -0.014, -0.023, -0.004, False),
     ("3D refinement stage (5g)", -0.042, -0.060, -0.024, True),
     ("3D refinement, redesign (5g-v2)", -0.025, -0.043, -0.008, False),
     ("No PDE layer (7b)", 0.002, -0.005, 0.009, False),
     ("PDE layer with fixed parameters (7b)", 0.004, -0.005, 0.012, False),
     ("Corrected evidential loss (7c)", 0.000, -0.011, 0.009, False)]
B = [("Cine pre-training of MyoSegNet (11b)", 0.0057, -0.0104, 0.0209),
     ("Second contrast C0/T2 as input (11a)", -0.0042, -0.0204, 0.0112),
     ("Transmurality loss term (11c-T)", -0.018, -0.0366, -0.0019),
     ("Ignore \u00b11 px boundary band (11c-B)", -0.0129, -0.0349, 0.0051),
     ("Dirichlet loss, soft contour target (11e)", -0.0074, -0.025, 0.0066),
     ("Grey-zone share predicted from image (11g)", -0.042, -0.050, -0.033)]
B = [b + (False,) for b in B]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.6), gridspec_kw={"height_ratios": [len(A), len(B)]}, sharex=True)
for ax, data, title in [(axes[0], A, "(a) versus the single-model baseline of the stage"),
                        (axes[1], B, "(b) versus the 3-seed ensemble (ens3)")]:
    for i, (lab, e, lo, hi, holm) in enumerate(data):
        y = len(data) - 1 - i
        col = BLUE if lo > 0 else (ORANGE if hi < 0 else INK2)
        ax.hlines(y, lo, hi, color=col, lw=1.5)
        ax.plot(e, y, "D" if holm else "o", color=col, ms=4.6 if holm else 3.8, mfc=col if holm else "white", mew=1.1)
        es = f"{e:+.4f}" if abs(e) < 0.001 else f"{e:+.3f}"
        ax.text(0.068, y, f"{es} [{lo:+.3f}; {hi:+.3f}]".replace("-", "\u2212"), va="center", fontsize=6.3, color=INK2)
    ax.set_yticks(range(len(data)), [d[0] for d in reversed(data)], fontsize=6.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.axvspan(-0.01, 0.01, color="#eef0f2", zorder=0)
    ax.set_title(title, loc="left", fontsize=7.8)
    ax.set_xlim(-0.07, 0.065)
axes[1].set_xlabel("\u0394 scar Dice, infarct patients, no filter (out-of-fold, n = 79; 95% CI)")
fig.text(0.99, 0.003, "diamond: significant after Holm (55 comparisons, stages 3\u201310); stage 11 is outside the "
         "family; grey band: \u00b10.01", ha="right", fontsize=6, color=INK2)
fig.tight_layout()
save(fig, "figS2_forest")
print("ok", sorted(p.name for p in OUT.iterdir()))
