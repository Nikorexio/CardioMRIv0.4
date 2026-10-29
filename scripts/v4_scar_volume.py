"""Stage 10a: scar volume and scar fraction of the LV myocardium (%LV) of the main system on the OOF patients.

Pre-registration: JOURNAL.md, "этап 10a — объём рубца и его доля ЛЖ; ПРЕДРЕГИСТРАЦИЯ до расчёта".

Inputs (no GPU): the saved ens3 OOF masks of the error audit (``outputs/v4/error_audit``), the L2 (A) filter refitted
leave-fold-out (as stage 5f), the mean u of ``edl_ens3`` per patient (``calibration/edl/patients.jsonl``) and the
EMIDEC clinical values of the inventory.  Output: ``outputs/v4/scar_volume/{patients.csv, report.json, agreement.png}``.

    python -I scripts/v4_scar_volume.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, patient_dice  # noqa: E402
from v4_open_test import INVENTORY, number  # noqa: E402
from v4_scar_filter import outer_keep  # noqa: E402

V4 = ROOT / "outputs/v4"
AUDIT = V4 / "error_audit"
OUT = V4 / "scar_volume"
B, SEED = 10_000, 2026
ALPHAS = (0.10, 0.20)
CATEGORIES = (0.0, 10.0, 20.0)          # %LV: 0 / (0, 10] / (10, 20] / > 20


# --------------------------------------------------------------------------- statistics
def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): two-way model, absolute agreement, single measurement (McGraw & Wong)."""
    data = np.stack([x, y], axis=1).astype(float)
    n, k = data.shape
    grand = data.mean()
    ss_rows = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((data - grand) ** 2).sum() - ss_rows - ss_cols
    msr, msc, mse = ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    return float(2 * cov / (x.var() + y.var() + (mx - my) ** 2))


def category(pct: np.ndarray) -> np.ndarray:
    return np.where(pct <= 0, 0, np.where(pct <= CATEGORIES[1], 1, np.where(pct <= CATEGORIES[2], 2, 3)))


def agreement(pred: np.ndarray, gt: np.ndarray) -> dict:
    diff = pred - gt
    return {"bias": float(diff.mean()), "loa_low": float(diff.mean() - 1.96 * diff.std(ddof=1)),
            "loa_high": float(diff.mean() + 1.96 * diff.std(ddof=1)), "icc_a1": icc_a1(pred, gt),
            "ccc": ccc(pred, gt), "spearman": float(spearmanr(pred, gt).statistic), "mae": float(np.abs(diff).mean())}


def with_ci(pred: np.ndarray, gt: np.ndarray) -> dict:
    point = agreement(pred, gt)
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in point}
    n = len(pred)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if np.ptp(gt[idx]) == 0:
            continue
        for k, v in agreement(pred[idx], gt[idx]).items():
            draws[k].append(v)
    return {k: [round(point[k], 4), round(float(np.nanpercentile(draws[k], 2.5)), 4),
                round(float(np.nanpercentile(draws[k], 97.5)), 4)] for k in point}


def paired_mean_ci(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    means = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def clopper_pearson(k: int, n: int) -> list[float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(k / n, 4), round(lo, 4), round(hi, 4)]


# --------------------------------------------------------------------------- data
def load() -> pd.DataFrame:
    pts = pd.read_csv(AUDIT / "patients.csv")
    comps = pd.read_csv(AUDIT / "components_ens3.csv")
    sc.COLUMNS = list(FEATURES)
    keep, _ = outer_keep(comps, pts, "l2_A")
    l2 = patient_dice(comps, pts, keep)
    assert abs(l2.mean() - 0.6975) < 5e-4, l2.mean()
    kept = comps[keep].groupby("case_id")["component"].apply(list).to_dict()
    rows = []
    for r in pts.itertuples():
        m = np.load(AUDIT / "masks" / f"{r.case_id}.npz")
        labels, myo, gt, gt_myo = m["labels"], m["myo"], m["gt"], m["gt_myo"]
        raw = labels > 0
        scar = np.isin(labels, kept.get(r.case_id, []))
        ml = r.unit_mm3 / 1000.0
        rows.append({"case_id": r.case_id, "dataset": r.dataset, "fold": r.fold, "pathological": bool(r.has_true_scar),
                     "scar_ml_gt": gt.sum() * ml, "scar_ml_pred": scar.sum() * ml, "scar_ml_raw": raw.sum() * ml,
                     "lv_ml_gt": gt_myo.sum() * ml, "lv_ml_pred": (myo | scar).sum() * ml,
                     "lv_ml_pred_raw": (myo | raw).sum() * ml})
    frame = pd.DataFrame(rows)
    frame["pct_gt"] = 100 * frame.scar_ml_gt / frame.lv_ml_gt
    frame["pct_pred"] = 100 * frame.scar_ml_pred / frame.lv_ml_pred.clip(lower=1e-9)
    frame["pct_raw"] = 100 * frame.scar_ml_raw / frame.lv_ml_pred_raw.clip(lower=1e-9)
    u = {}
    for line in (V4 / "calibration" / "edl" / "patients.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d["system"] == "ens3":
            u[d["case_id"]] = d["mean_u_pred_myo"]
    frame["u_edl"] = frame.case_id.map(u)
    assert frame.u_edl.notna().all()
    inv = pd.read_csv(INVENTORY).set_index("case_id")
    frame["troponin"] = frame.case_id.map(inv["clin_troponin"]).map(number)
    frame["fevg"] = frame.case_id.map(inv["clin_fevg"]).map(number)
    return frame


# --------------------------------------------------------------------------- correction and conformal intervals
def corrected(frame: pd.DataFrame, pred: str, gt: str) -> np.ndarray:
    """Linear V_GT ~ a + b V_pred fitted on the other folds (V_pred > 0 only); V_pred = 0 stays 0."""
    out = frame[pred].to_numpy(float).copy()
    for k in sorted(frame.fold.unique()):
        train = frame[(frame.fold != k) & (frame[pred] > 0)]
        b, a = np.polyfit(train[pred], train[gt], 1)
        held = (frame.fold == k).to_numpy() & (frame[pred] > 0).to_numpy()
        out[held] = np.clip(a + b * frame.loc[held, pred].to_numpy(float), 0, None)
    return out


def conformal(frame: pd.DataFrame, pred: str, gt: str, sigma: dict, alpha: float) -> dict:
    lo = np.zeros(len(frame))
    hi = np.zeros(len(frame))
    v, y = frame[pred].to_numpy(float), frame[gt].to_numpy(float)
    for k in sorted(frame.fold.unique()):
        cal = (frame.fold != k).to_numpy()
        held = ~cal
        s_cal = sigma["fn"](frame[cal], frame[cal])
        scores = np.abs(y[cal] - v[cal]) / s_cal
        n = len(scores)
        rank = min(n, math.ceil((n + 1) * (1 - alpha)))
        q = np.sort(scores)[rank - 1]
        s_held = sigma["fn"](frame[held], frame[cal])
        lo[held] = np.maximum(0, v[held] - q * s_held)
        hi[held] = v[held] + q * s_held
    covered = (y >= lo - 1e-9) & (y <= hi + 1e-9)
    width = hi - lo
    path = frame.pathological.to_numpy()
    return {"coverage": clopper_pearson(int(covered.sum()), len(y)),
            "coverage_path": clopper_pearson(int(covered[path].sum()), int(path.sum())),
            "coverage_normals": clopper_pearson(int(covered[~path].sum()), int((~path).sum())),
            "width_mean": round(float(width.mean()), 3), "width_median": round(float(np.median(width)), 3),
            "width_mean_path": round(float(width[path].mean()), 3),
            "includes_zero_normals": round(float((lo[~path] <= 0).mean()), 3),
            "includes_zero_path": round(float((lo[path] <= 0).mean()), 3),
            "_width": width}


def sigmas(pred: str, unit: float) -> dict:
    return {
        "S1_constant": {"fn": lambda f, cal: np.ones(len(f))},
        "S2_relative": {"fn": lambda f, cal: unit + f[pred].to_numpy(float)},
        "S3_u_scaled": {"fn": lambda f, cal: unit + f[pred].to_numpy(float) * f.u_edl.to_numpy(float)
                        / float(np.median(cal.u_edl))},
    }


# --------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = load()
    f.to_csv(OUT / "patients.csv", index=False)
    path = f.pathological.to_numpy()
    report: dict = {"n": int(len(f)), "pathological": int(path.sum()),
                    "gt_scar_ml_median_path": round(float(f.scar_ml_gt[path].median()), 2),
                    "gt_pct_median_path": round(float(f.pct_gt[path].median()), 2)}
    agree = {}
    for label, pred, gt in (("scar_ml", "scar_ml_pred", "scar_ml_gt"), ("pct_lv", "pct_pred", "pct_gt"),
                            ("scar_ml_raw", "scar_ml_raw", "scar_ml_gt"), ("pct_lv_raw", "pct_raw", "pct_gt"),
                            ("lv_myo_ml", "lv_ml_pred", "lv_ml_gt")):
        agree[label] = {"all": with_ci(f[pred].to_numpy(float), f[gt].to_numpy(float)),
                        "pathological": with_ci(f[pred][path].to_numpy(float), f[gt][path].to_numpy(float))}
        for ds in ("EMIDEC", "MyoPS"):
            sel = (f.dataset == ds).to_numpy()
            agree[label][ds] = {k: round(v, 4) for k, v in agreement(f[pred][sel].to_numpy(float),
                                                                      f[gt][sel].to_numpy(float)).items()}
    report["agreement"] = agree
    report["claims"] = {
        k: {"good_icc_lower_gt_0.75": agree[k]["all"]["icc_a1"][1] > 0.75,
            "excellent_icc_lower_gt_0.90": agree[k]["all"]["icc_a1"][1] > 0.90,
            "systematic_bias": not (agree[k]["all"]["bias"][1] <= 0 <= agree[k]["all"]["bias"][2])}
        for k in ("scar_ml", "pct_lv")}
    cg, cp = category(f.pct_gt.to_numpy()), category(f.pct_pred.to_numpy())
    report["categories"] = {"kappa_linear": round(float(cohen_kappa_score(cg, cp, weights="linear")), 4),
                            "exact_agreement": round(float((cg == cp).mean()), 4),
                            "table_gt_rows_pred_cols": {str(k): {str(c): int(v) for c, v in row.items()} for k, row in pd.crosstab(cg, cp).to_dict(orient="index").items()}}
    # correction
    corr = {}
    for label, pred, gt in (("scar_ml", "scar_ml_pred", "scar_ml_gt"), ("pct_lv", "pct_pred", "pct_gt")):
        c = corrected(f, pred, gt)
        y, v = f[gt].to_numpy(float), f[pred].to_numpy(float)
        corr[label] = {"agreement_after": with_ci(c, y),
                       "abs_error_after_minus_before": paired_mean_ci(np.abs(c - y) - np.abs(v - y))}
        f[f"{pred}_corr"] = c
    report["correction"] = corr
    # conformal intervals
    conf, widths = {}, {}
    for label, pred, gt, unit, names in (("scar_ml", "scar_ml_pred", "scar_ml_gt", 1.0, ("S1_constant", "S2_relative", "S3_u_scaled")),
                                         ("pct_lv", "pct_pred", "pct_gt", 1.0, ("S1_constant", "S2_relative"))):
        sig = sigmas(pred, unit)
        for alpha in ALPHAS:
            for name in names:
                res = conformal(f, pred, gt, sig[name], alpha)
                widths[(label, alpha, name)] = res.pop("_width")
                conf[f"{label}/alpha{alpha}/{name}"] = res
    for alpha in ALPHAS:
        conf[f"scar_ml/alpha{alpha}/S3-S2_width"] = paired_mean_ci(widths[("scar_ml", alpha, "S3_u_scaled")]
                                                                   - widths[("scar_ml", alpha, "S2_relative")])
    report["conformal"] = conf
    # clinical (EMIDEC, descriptive)
    em = f[f.dataset == "EMIDEC"]
    clin = {}
    for col in ("troponin", "fevg"):
        sub = em[em[col].notna()]
        clin[col] = {"n": int(len(sub))}
        for q in ("pct_gt", "pct_pred", "scar_ml_gt", "scar_ml_pred"):
            res = spearmanr(sub[q], sub[col])
            clin[col][q] = [round(float(res.statistic), 3), round(float(res.pvalue), 4)]
    report["clinical_emidec"] = clin
    atomic_write_json(report, OUT / "report.json")
    figure(f)
    print(json.dumps(report, indent=1, ensure_ascii=False))


def figure(f: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    colors = np.where(f.dataset == "EMIDEC", "#2a78d6", "#eb6834")
    for row, (pred, gt, unit, name) in enumerate((("scar_ml_pred", "scar_ml_gt", "мл", "объём рубца"),
                                                  ("pct_pred", "pct_gt", "%", "доля ЛЖ"))):
        x, y = f[gt].to_numpy(float), f[pred].to_numpy(float)
        ax = axes[row, 0]
        ax.scatter(x, y, s=12, c=colors, alpha=0.8)
        top = max(x.max(), y.max()) * 1.05
        ax.plot([0, top], [0, top], "k--", lw=0.8)
        ax.set_xlabel(f"эталон, {unit}")
        ax.set_ylabel(f"v4_ens15 (OOF), {unit}")
        ax.set_title(f"{name}: ICC {icc_a1(y, x):.3f}".replace(".", ","))
        ax = axes[row, 1]
        mean, diff = (x + y) / 2, y - x
        ax.scatter(mean, diff, s=12, c=colors, alpha=0.8)
        b, sd = diff.mean(), diff.std(ddof=1)
        for v, style in ((b, "-"), (b - 1.96 * sd, "--"), (b + 1.96 * sd, "--")):
            ax.axhline(v, color="k", ls=style, lw=0.8)
        ax.set_xlabel(f"среднее, {unit}")
        ax.set_ylabel(f"pred − эталон, {unit}")
        ax.set_title(f"Бланд — Альтман\nсмещение {b:+.2f}, пределы {b - 1.96 * sd:+.1f}…{b + 1.96 * sd:+.1f}"
                     .replace(".", ","))
    axes[0, 0].scatter([], [], c="#2a78d6", label="EMIDEC")
    axes[0, 0].scatter([], [], c="#eb6834", label="MyoPS")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "agreement.png", dpi=200)


if __name__ == "__main__":
    main()
