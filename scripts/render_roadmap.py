"""Historical roadmap figures: the best configuration of each generation on the same out-of-fold patients.

All maps come from one evaluator (FRONTIER ``frontier/evaluate.py``), one held-out fold per patient:
  v0.3.2  v1 recipe, seed 2026 (shim of v0.3.2 ``outputs/cv_freq``)          -> History/outputs/eval/v032_v1_s2026
  v0.4    ens3 of cv_nocmr (masks, = OOF analogue of v4_ens15)                 -> FRONTIER/outputs/eval/v04_ens3
          + uncertainty companion edl_ens3 (corrected Dirichlet loss, 7c)      -> History/outputs/eval/v04_edl_ens3
  FRONTIER m1f-D (two-head ScarSegNet, P_Bet of the fuzzy D-S head, Bel / Pl)  -> FRONTIER/outputs/eval/fr3m_m1f_splitD
  FRONTIERv2: same maps as FRONTIER; new = volume interval C3-w                 -> FRONTIERv2/outputs/wp/c3w_intervals.csv

Patient selection rule (fixed before rendering, by OOF metrics only):
  A  EMIDEC pathological whose FRONTIER scar Dice is closest to the median of EMIDEC pathological;
  B  MyoPS pathological, same rule within MyoPS;
  C  EMIDEC normal with false scar in v0.3.2 raw output (first by case id) -- what the L2 filter fixes;
  D  pathological with the largest scar-Dice gain v0.3.2 -> FRONTIER (illustrates the maximum, not the typical, change);
  E  pathological with the largest scar-Dice loss v0.3.2 -> FRONTIER (the regression side).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import ndimage

SCI = Path("D:/Science")
H = SCI / "CardioMRIHistory"
OUT = H / "outputs" / "roadmap"
OUT.mkdir(parents=True, exist_ok=True)
EV = {"v032": H / "outputs/eval/v032_v1_s2026",
      "v04": SCI / "CardioMRIFRONTIER/outputs/eval/v04_ens3",
      "v04edl": H / "outputs/eval/v04_edl_ens3",
      "fr": SCI / "CardioMRIFRONTIER/outputs/eval/fr3m_m1f_splitD"}
import sys
sys.path.insert(0, str(SCI / "CardioMRIFRONTIER")); sys.path.insert(0, str(SCI / "CardioMRIFRONTIER/scripts"))
import fr_k1  # noqa: E402  (read-only import from the frozen FRONTIER tree)
KEPT: dict = {}
MANIFEST = pd.read_csv(SCI / "CardioMRIv0.4/data/v4_manifest.csv")


def per_patient(key):
    m = pd.read_csv(EV[key] / "metrics.csv")
    return m.set_index("case_id")


def kept_mask(key, case):
    """Final scar mask after the L2 filter (components kept), from components_oof + labels."""
    z = np.load(EV[key] / "cases" / f"{case}.npz")
    lab = z["labels"]
    met = per_patient(key)
    return z, lab


def choose():
    a, f = per_patient("v032"), per_patient("fr")
    col = "dice_l2"
    df = pd.DataFrame({"ds": f["dataset"], "path": f["has_true_scar"],
                       "fr": f[col], "v1": a[col].reindex(f.index)})
    path = df[df["path"].astype(bool)]
    out = {}
    for tag, ds in (("A", "EMIDEC"), ("B", "MyoPS")):
        sub = path[path.ds == ds]
        out[tag] = (sub.fr - sub.fr.median()).abs().idxmin()
    norms = df[(~df["path"].astype(bool)) & (df.ds == "EMIDEC")].index
    fp = [c for c in sorted(norms) if np.load(EV["v032"] / "cases" / f"{c}.npz")["labels"].any()]
    out["C"] = fp[0]
    gain = (path.fr - path.v1)
    out["D"] = gain.idxmax()
    out["E"] = gain.idxmin()
    return out, col


def image(case):
    row = MANIFEST[MANIFEST.case_id == case].iloc[0]
    p = row.image.replace("${data_root}", "D:/Science/data")
    return np.asarray(nib.load(p).dataobj, dtype=np.float32)


def outline(ax, m, color, lw=1.2, ls="-"):
    if m.any():
        ax.contour(m.T.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def final_scar(key, z, case):
    if key not in KEPT:
        pp = pd.read_csv(EV[key] / "patients_oof.csv")
        cc = pd.read_csv(EV[key] / "components_oof.csv")
        KEPT[key] = cc[fr_k1.kept_components(pp, cc)].groupby("case_id")["component"].apply(list).to_dict()
    return np.isin(z["labels"], KEPT[key].get(case, []))


def render(case, tag, col, intervals):
    img = image(case)
    zs = {k: np.load(EV[k] / "cases" / f"{case}.npz") for k in EV}
    gt_s, gt_m = zs["fr"]["gt_scar"], zs["fr"]["gt_myocardium"]
    raw1 = zs["v032"]["labels"] > 0
    k = (int(np.argmax(gt_s.sum((0, 1)))) if gt_s.any()
         else int(np.argmax(raw1.sum((0, 1)))) if raw1.any() else int(np.argmax(gt_m.sum((0, 1)))))
    heart = (gt_m | gt_s)[..., k]
    ys, xs = np.nonzero(heart)
    c0, c1 = ys.mean(), xs.mean()
    r = int(max(np.ptp(ys), np.ptp(xs)) * 0.85 + 12)
    sl = (slice(max(int(c0) - r, 0), int(c0) + r), slice(max(int(c1) - r, 0), int(c1) + r))
    im = img[..., k][sl]
    lo, hi = np.percentile(im, (1, 99.5))
    rows = [("v0.3.2 · v1", "v032", "v032", "u Дирихле (K/S)"),
            ("v0.4 · ens3 (+edl u)", "v04", "v04edl", "u edl_ens3"),
            ("FRONTIER · m1f-D", "fr", "fr", "Pl − Bel (зона неоднозначности)")]
    fig, axes = plt.subplots(len(rows), 4, figsize=(11, 8.4), dpi=130)
    met = {k: per_patient(k) for k in ("v032", "v04", "fr")}
    for i, (name, km, ku, ulabel) in enumerate(rows):
        z, zu = zs[km], zs[ku]
        scar = final_scar(km, z, case)[..., k][sl]
        removed = (z["labels"][..., k][sl] > 0) & ~scar
        myo = z["myocardium"][..., k][sl]
        p = z["p_scar"][..., k][sl].astype(np.float32)
        ax = axes[i]
        ax[0].imshow(im.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        outline(ax[0], gt_m[..., k][sl], "#7fd4ff", 1.0)
        outline(ax[0], gt_s[..., k][sl], "#ffd23f", 1.4)
        ax[1].imshow(im.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        ov = np.zeros(myo.shape + (4,))
        ov[myo] = (0.2, 0.6, 1.0, 0.30)
        ov[scar] = (1.0, 0.2, 0.25, 0.55)
        if km == "fr":                                    # review zone: in the mask, P_Bet < 0.5
            rz = scar & (p < 0.5)
            ov[rz] = (1.0, 0.85, 0.0, 0.85)
        ax[1].imshow(np.transpose(ov, (1, 0, 2)), origin="lower")
        outline(ax[1], gt_s[..., k][sl], "#ffd23f", 1.0, "--")
        outline(ax[1], removed, "white", 1.0, ":")
        region = ndimage.binary_dilation(myo | gt_m[..., k][sl] | gt_s[..., k][sl], iterations=3)
        ax[2].imshow(im.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        hm = ax[2].imshow(np.ma.masked_where(~region, p).T, cmap="magma", vmin=0, vmax=1, origin="lower", alpha=0.9)
        if ku == "fr":
            u = (zu["pl_scar"] - zu["bel_scar"])[..., k][sl].astype(np.float32)
            umax = 1.0
        else:
            u = zu["u"][..., k][sl].astype(np.float32)
            umax = float(np.percentile(zu["u"][(zu["gt_myocardium"] | zu["myocardium"])], 99)) or 1.0
        ax[3].imshow(im.T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        um = ax[3].imshow(np.ma.masked_where(~region, u).T, cmap="viridis", vmin=0, vmax=umax, origin="lower", alpha=0.85)
        d = met[km].loc[case]
        ax[0].set_ylabel(name, fontsize=10, fontweight="bold")
        ax[1].set_title(f"Dice рубца {d[col]:.2f} · миокарда {d['dice_myo']:.2f}", fontsize=8.5)
        ax[2].set_title("P(рубец)" + (" = P_Bet ветви ДШ" if km == "fr" else ""), fontsize=8.5)
        ax[3].set_title(ulabel, fontsize=8.5)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
    axes[0][0].set_title(f"{case} · срез {k + 1} · эксперт", fontsize=8.5)
    fig.colorbar(hm, ax=axes[-1, 2], orientation="horizontal", fraction=0.05, pad=0.04, label="P(рубец)")
    fig.colorbar(um, ax=axes[-1, 3], orientation="horizontal", fraction=0.05, pad=0.04,
                 label="неопределённость (шкала строки)")
    fig.text(0.5, 0.06, "жёлтый — рубец эксперта, голубой — миокард эксперта; заливка: синий — миокард, красный — рубец "
             "после фильтра L2,\nжёлтый — зона «на проверку» (P_Bet < 0.5); белый пунктир — компоненты, удалённые фильтром",
             ha="center", va="top", fontsize=8)
    fig.suptitle(f"{tag}: {case}", fontsize=11)
    fig.savefig(OUT / f"case_{tag}_{case}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    picks, col = choose()
    ints = {"fr": pd.read_csv(SCI / "CardioMRIFRONTIER/outputs/fr3m/cover/intervals.csv").set_index("case_id"),
            "v2": pd.read_csv(SCI / "CardioMRIFRONTIERv2/outputs/wp/c3w_intervals.csv").set_index("case_id")}
    for tag, case in picks.items():
        render(case, tag, col, ints)
    (OUT / "picks.json").write_text(json.dumps({"picks": picks, "dice_column": col}, indent=1), "utf-8")
    print(picks, col)


if __name__ == "__main__":
    main()
