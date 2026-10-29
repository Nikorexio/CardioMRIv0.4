"""Checks prompted by the external review of v0.4 (``REVIEW.md``); CPU only, saved artefacts only.

Pre-registration / protocol: JOURNAL.md, "внешнее ревью v0.4 — проверка утверждений; ПРЕДРЕГИСТРАЦИЯ доп. расчётов".

``thresholds``  5c: scar threshold chosen on the saved inner counts (``cv_nested_s2026/fold_k/curves_inner.csv``) with
                pathological / normal from the manifest ``has_scar`` instead of the ``Case_P`` / ``Case_N`` prefix, applied
                to the saved outer counts; scar Dice of the pathological without filter (descriptive).
``kappa``       10c: 5 x 5 confusion matrix and weighted-kappa variants with patient bootstrap CIs (descriptive).
``mondrian``    10a-M: Mondrian (V_pred = 0 / > 0) conformal intervals of scar volume and %LV (pre-registered, post hoc to
                10a), same leave-fold-out convention as ``v4_scar_volume.py``.
``family``      primary pre-registered comparisons of v0.4 (numbers as written in JOURNAL.md): SE from the CI, z, approximate
                p, MDE at 80 % power, Holm over the family (descriptive; no decision changes).

Output: ``outputs/v4/review_checks/``.  Test sets are not touched.

    python -I scripts/v4_review_checks.py thresholds|kappa|mondrian|family
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.aha import category  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "review_checks"
B, SEED = 10_000, 2026


def paired_ci(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    means = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


# --------------------------------------------------------------------------- thresholds (5c)
def scar_dice(frame: pd.DataFrame) -> np.ndarray:
    inter = frame.scar_inter.to_numpy(float)
    total = (frame.scar_pred + frame.scar_gt).to_numpy(float)
    return np.where(total == 0, 1.0, (2 * inter + 1e-8) / (total + 1e-8))


def select_scar(curves: pd.DataFrame, flags: dict, rule: str) -> tuple[float, int, int]:
    """Scar rule of ``v4_nested_thresholds.select_thresholds`` with a choice of the pathological / normal split."""
    curves = curves.sort_values(["case_id", "t_index"])
    grid = curves.threshold.drop_duplicates().sort_values().to_numpy()
    ids = curves.case_id.drop_duplicates().tolist()
    if rule == "prefix":
        pathological = np.array([c.upper().startswith("CASE_P") for c in ids])
        normal = np.array([c.upper().startswith("CASE_N") for c in ids])
    else:
        pathological = np.array([bool(flags[c]) for c in ids])
        normal = ~pathological
    weight = np.ones(len(ids))
    if rule == "has_scar_balanced":          # every dataset weighs the same among the pathological
        datasets = curves.drop_duplicates("case_id").dataset.to_numpy()
        for name in set(datasets):
            sel = pathological & (datasets == name)
            weight[sel] = 1.0 / sel.sum()
    dice = scar_dice(curves).reshape(-1, len(grid))
    score = (dice[pathological] * weight[pathological, None]).sum(0) / weight[pathological].sum()
    fp = (curves.scar_pred.to_numpy().reshape(-1, len(grid)) > 0)[normal].mean(0)
    best = int(np.argmax(score - 1e-6 * fp - 1e-9 * np.abs(grid - 0.5)))
    return float(grid[best]), int(pathological.sum()), int(normal.sum())


def command_thresholds(args) -> None:
    manifest = pd.read_csv(ROOT / "data/v4_manifest.csv")
    flags = {r.case_id: r.has_scar for r in manifest.itertuples() if r.role == "cv"}
    run = V4 / "cv_nested_s2026"
    held, report = {}, {"rules": {}}
    for rule in ("prefix", "has_scar", "has_scar_balanced"):
        parts, chosen = [], []
        for k in range(5):
            inner = pd.read_csv(run / f"fold_{k}/curves_inner.csv")
            outer = pd.read_csv(run / f"fold_{k}/curves_outer.csv")
            t, n_path, n_norm = select_scar(inner, flags, rule)
            chosen.append({"fold": k, "scar": t, "n_inner_pathological": n_path, "n_inner_normal": n_norm})
            frame = outer[np.isclose(outer.threshold, t)].copy()
            frame["dice"] = scar_dice(frame)
            frame["false_scar"] = frame.scar_pred > 0
            parts.append(frame[["dataset", "case_id", "dice", "false_scar"]])
        held[rule] = pd.concat(parts).set_index("case_id")
        report["rules"][rule] = {"thresholds": chosen}
    base = held["prefix"]
    path = base.index.map(lambda c: bool(flags[c])).to_numpy()
    report["prefix_scar_pathological"] = round(float(base.dice[path].mean()), 4)
    for rule in ("has_scar", "has_scar_balanced"):
        alt = held[rule].loc[base.index]
        out = {}
        for label, mask in (("pathological", path), ("EMIDEC", path & (base.dataset == "EMIDEC").to_numpy()),
                            ("MyoPS", path & (base.dataset == "MyoPS").to_numpy())):
            out[label] = {"n": int(mask.sum()), "mean": round(float(alt.dice[mask].mean()), 4),
                          "delta_vs_prefix": paired_ci((alt.dice - base.dice).to_numpy()[mask])}
        out["normals_false_scar"] = [round(float(base.false_scar[~path].mean()), 4),
                                     round(float(alt.false_scar[~path].mean()), 4)]
        report["rules"][rule]["oof"] = out
        print(rule, out)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, OUT / "thresholds.json")


# --------------------------------------------------------------------------- kappa (10c)
K = 5
W_LINEAR = 1 - np.abs(np.subtract.outer(range(K), range(K))) / (K - 1)


def weighted_kappa(counts: np.ndarray, w00: float = 1.0) -> float:
    o = counts.astype(float).copy()
    o[0, 0] *= w00
    if o.sum() == 0:
        return float("nan")
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    pe = (W_LINEAR * e).sum()
    return float(((W_LINEAR * o).sum() - pe) / (1 - pe))


def kappa_variants(per_patient: np.ndarray, per_patient_sub: dict) -> dict:
    total = per_patient.sum(0)
    out = {"all": weighted_kappa(total), "w00_0.1": weighted_kappa(total, 0.1)}
    for name, arr in per_patient_sub.items():
        out[name] = weighted_kappa(arr.sum(0))
    return out


def command_kappa(args) -> None:
    seg = pd.read_csv(V4 / "transmurality/segments.csv")
    seg = seg[seg.variant == "primary"].copy()
    seg["r"], seg["p"] = category(seg.t_ref.to_numpy()), category(seg.t_pred.to_numpy())
    patients = seg.case_id.drop_duplicates().tolist()
    index = {c: i for i, c in enumerate(patients)}

    def cube(mask: np.ndarray) -> np.ndarray:
        arr = np.zeros((len(patients), K, K))
        sub = seg[mask]
        np.add.at(arr, (sub.case_id.map(index).to_numpy(), sub.r.to_numpy(), sub.p.to_numpy()), 1)
        return arr

    every = np.ones(len(seg), bool)
    subsets = {"ref_scar": (seg.r > 0).to_numpy(), "ref_or_pred_scar": ((seg.r > 0) | (seg.p > 0)).to_numpy(),
               "pathological_patients": seg.pathological.to_numpy(bool)}
    full = cube(every)
    cubes = {k: cube(m) for k, m in subsets.items()}
    point = kappa_variants(full, cubes)
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in point}
    for _ in range(B):
        idx = rng.integers(0, len(patients), len(patients))
        for k, v in kappa_variants(full[idx], {n: c[idx] for n, c in cubes.items()}).items():
            draws[k].append(v)
    report = {"n_segments": int(len(seg)), "n_ref_scar": int(subsets["ref_scar"].sum()),
              "confusion_ref_rows_pred_cols": full.sum(0).astype(int).tolist(),
              "kappa_linear": {k: [round(point[k], 4), round(float(np.nanpercentile(draws[k], 2.5)), 4),
                                   round(float(np.nanpercentile(draws[k], 97.5)), 4)] for k in point}}
    print(report)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, OUT / "kappa10c.json")


# --------------------------------------------------------------------------- Mondrian intervals (10a-M)
def mondrian(frame: pd.DataFrame, pred: str, gt: str, sigma, alpha: float) -> dict:
    v, y = frame[pred].to_numpy(float), frame[gt].to_numpy(float)
    group = v > 0
    lo, hi = np.zeros(len(frame)), np.zeros(len(frame))
    infinite = 0
    for k in sorted(frame.fold.unique()):
        held_fold = (frame.fold == k).to_numpy()
        for g in (False, True):
            cal = ~held_fold & (group == g)
            held = held_fold & (group == g)
            if not held.any():
                continue
            scores = np.abs(y[cal] - v[cal]) / sigma(frame[cal])
            n = len(scores)
            rank = math.ceil((n + 1) * (1 - alpha))
            q = np.inf if rank > n else np.sort(scores)[rank - 1]
            infinite += int(np.isinf(q)) * int(held.sum())
            s_held = sigma(frame[held])
            lo[held] = np.maximum(0, v[held] - q * s_held)
            hi[held] = v[held] + q * s_held
    return {"lo": lo, "hi": hi, "group": group, "infinite": infinite}


def summarise(frame: pd.DataFrame, gt: str, res: dict) -> dict:
    from v4_scar_volume import clopper_pearson
    y = frame[gt].to_numpy(float)
    covered = (y >= res["lo"] - 1e-9) & (y <= res["hi"] + 1e-9)
    width = res["hi"] - res["lo"]
    path, g = frame.pathological.to_numpy(bool), res["group"]
    return {"coverage": clopper_pearson(int(covered.sum()), len(y)),
            "coverage_group_pos": clopper_pearson(int(covered[g].sum()), int(g.sum())),
            "coverage_group_zero": clopper_pearson(int(covered[~g].sum()), int((~g).sum())),
            "coverage_path": clopper_pearson(int(covered[path].sum()), int(path.sum())),
            "coverage_normals": clopper_pearson(int(covered[~path].sum()), int((~path).sum())),
            "width_mean": round(float(width.mean()), 3), "width_mean_group_pos": round(float(width[g].mean()), 3),
            "upper_group_zero": sorted({round(float(h), 2) for h in res["hi"][~g]}),
            "infinite_intervals": res["infinite"]}


def command_mondrian(args) -> None:
    from v4_scar_volume import conformal, sigmas
    frame = pd.read_csv(V4 / "scar_volume/patients.csv")
    report = {}
    for label, pred, gt in (("scar_ml", "scar_ml_pred", "scar_ml_gt"), ("pct_lv", "pct_pred", "pct_gt")):
        sig = sigmas(pred, 1.0)
        for alpha in (0.10, 0.20):
            for name in ("S1_constant", "S2_relative"):
                fn = sig[name]["fn"]
                res = mondrian(frame, pred, gt, lambda f, fn=fn: fn(f, f), alpha)
                out = summarise(frame, gt, res)
                marginal = conformal(frame, pred, gt, sig[name], alpha)
                width_m = marginal.pop("_width")
                g = res["group"]
                out["marginal_10a"] = {"coverage_path": marginal["coverage_path"],
                                       "width_mean_group_pos": round(float(width_m[g].mean()), 3)}
                out["width_delta_group_pos_vs_10a"] = paired_ci((res["hi"] - res["lo"] - width_m)[g])
                report[f"{label}/alpha{alpha}/{name}"] = out
                print(label, alpha, name, out["coverage_group_pos"], out["coverage_path"], out["coverage_normals"],
                      out["width_mean_group_pos"], out["marginal_10a"], out["upper_group_zero"])
    s2 = [report[f"scar_ml/alpha{a}/S2_relative"] for a in (0.10, 0.20)]
    report["claim_mondrian_fixes_path_undercoverage"] = bool(all(
        r["coverage_group_pos"][0] >= 1 - a and r["coverage_path"][0] >= 1 - a for r, a in zip(s2, (0.10, 0.20))))
    print("claim:", report["claim_mondrian_fixes_path_undercoverage"])
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, OUT / "mondrian.json")


# --------------------------------------------------------------------------- family of primary comparisons
# (stage, comparison, n, estimate, lo, hi, null, claim) as written in JOURNAL.md (line of the result in brackets).
# claim: "two" -- H0 delta = null (two-sided); "greater" -- H0 value <= null; "less" -- H0 value >= null.
FAMILY = [
    ("3", "v4_base - v1: scar path. (79) [~312]", 79, -0.008, -0.021, 0.004, 0, "two"),
    ("4", "l2_A_ds - l2_A: scar all (140) [~344]", 140, -0.010, -0.024, 0.004, 0, "two"),
    ("4", "hnm + l2_A - l2_A: scar all (140) [~344]", 140, -0.007, -0.025, 0.012, 0, "two"),
    ("abl", "nocmr - base: scar path. [~437]", 79, 0.006, -0.010, 0.024, 0, "two"),
    ("abl", "nocmr - base: scar all + L2 [~440]", 105, 0.011, -0.013, 0.038, 0, "two"),
    ("T1", "EMIDEC test v4_s2026 - v1_ens: scar all [~372]", 20, -0.059, -0.124, -0.012, 0, "two"),
    ("T1", "CMR-MULTI test v4 - (v1_ens + det. v2): myo [~379]", 10, 0.084, 0.051, 0.120, 0, "two"),
    ("T1", "Karim v4 - v1_ens: myo [~382]", 15, 0.087, 0.055, 0.122, 0, "two"),
    ("5a", "K1 none - K0: scar path. [~505]", 79, -0.023, -0.042, -0.003, 0, "two"),
    ("5a", "K1 none - K0: scar all + L2", 105, -0.014, -0.048, 0.019, 0, "two"),
    ("5a", "K2 crossfit - K0: scar path.", 79, -0.007, -0.024, 0.011, 0, "two"),
    ("5a", "K2 crossfit - K0: scar all + L2", 105, -0.004, -0.035, 0.027, 0, "two"),
    ("5a", "K3 dilate - K0: scar path.", 79, -0.0004, -0.010, 0.009, 0, "two"),
    ("5a", "K3 dilate - K0: scar all + L2", 105, 0.021, -0.015, 0.060, 0, "two"),
    ("5b", "DARTS - base: scar path. [~545]", 79, -0.004, -0.022, 0.010, 0, "two"),
    ("5b", "DARTS - base: scar all + L2", 105, -0.019, -0.044, 0.004, 0, "two"),
    ("5b", "DARTS - random: scar path.", 79, -0.006, -0.017, 0.004, 0, "two"),
    ("5b", "DARTS - random: scar all + L2", 105, -0.017, -0.041, 0.004, 0, "two"),
    ("5c", "nested - nocmr: scar path. [~628]", 79, 0.002, -0.004, 0.008, 0, "two"),
    ("5c", "nested - nocmr: scar all + L2", 105, -0.002, -0.027, 0.025, 0, "two"),
    ("5d", "pu - nocmr: scar path. [~716]", 79, -0.017, -0.033, -0.004, 0, "two"),
    ("5d", "pu - nocmr: scar all + L2", 105, -0.015, -0.034, 0.004, 0, "two"),
    ("5d", "pall - nocmr: scar path.", 79, -0.014, -0.023, -0.004, 0, "two"),
    ("5d", "pall - nocmr: scar all + L2", 105, -0.012, -0.031, 0.004, 0, "two"),
    ("5f", "ens3 - nocmr: scar path. [~786]", 79, 0.024, 0.017, 0.031, 0, "two"),
    ("5f", "ens3 - nocmr: scar all + L2", 105, 0.030, 0.018, 0.044, 0, "two"),
    ("T2", "EMIDEC test v4_ens15 - v1_ens: scar all + L2 [~829]", 20, 0.002, -0.008, 0.016, 0, "two"),
    ("T2", "EMIDEC test v4_ens15 - v4_s2026: scar all + L2 [~830]", 20, 0.062, 0.015, 0.124, 0, "two"),
    ("5f-b", "base_ens3 - ens3 (105): scar path., non-inf. -0.02 [~876]", 79, -0.011, -0.033, 0.009, -0.02, "greater"),
    ("5f-b", "base_ens3 - ens3 (105): scar all + L2, non-inf. -0.02", 105, -0.059, -0.102, -0.021, -0.02, "greater"),
    ("5f-c", "emfilt - ens3: scar all + L2, non-inf. -0.02 [~906]", 105, -0.047, -0.088, -0.014, -0.02, "greater"),
    ("5g", "3D A - (2D + L2): scar path. [~996]", 79, -0.042, -0.060, -0.024, 0, "two"),
    ("5g", "3D A + L2 - (2D + L2): scar all", 105, -0.025, -0.058, 0.013, 0, "two"),
    ("5g-v2", "A - (2D + L2): scar path. [~1062]", 79, -0.025, -0.043, -0.008, 0, "two"),
    ("5g-v2", "A + L2 - (2D + L2): scar all", 105, -0.012, -0.042, 0.021, 0, "two"),
    ("7a", "ens3 raw ECE > 0.05 (biased) [~1123]", 105, 0.078, 0.067, 0.090, 0.05, "greater"),
    ("7a", "ens3 isotonic ECE < 0.02 (calibrated)", 105, 0.010, 0.007, 0.021, 0.02, "less"),
    ("7a", "ens3 + L2: handoff 20 % gain > 0 [~1139]", 105, 0.031, 0.006, 0.050, 0, "greater"),
    ("7b", "pde0 - base: scar path. [~1179]", 79, 0.002, -0.005, 0.009, 0, "two"),
    ("7b", "pde0 - base: scar all + L2", 105, -0.003, -0.024, 0.016, 0, "two"),
    ("7b", "pdefix - base: scar path.", 79, 0.004, -0.005, 0.012, 0, "two"),
    ("7b", "pdefix - base: scar all + L2", 105, 0.004, -0.012, 0.018, 0, "two"),
    ("7c", "AUROC u ens3 > 0.5 [~1232]", 105, 0.689, 0.673, 0.705, 0.5, "greater"),
    ("7c", "edl - nocmr: scar path., non-inf. -0.02 [~1235]", 79, 0.000, -0.011, 0.009, -0.02, "greater"),
    ("7c", "edl - nocmr: scar all + L2, non-inf. -0.02", 105, 0.003, -0.013, 0.018, -0.02, "greater"),
    ("7c-f", "edl_ens3 + L2ext - ens3 + L2, non-inf. -0.02 [~1266]", 105, -0.034, -0.066, -0.007, -0.02, "greater"),
    ("10a", "ICC scar volume > 0.75 [~1623]", 105, 0.865, 0.802, 0.914, 0.75, "greater"),
    ("10a", "ICC %LV > 0.75", 105, 0.893, 0.847, 0.927, 0.75, "greater"),
    ("10a", "bias scar volume != 0 (ml)", 105, 3.3, 1.3, 5.5, 0, "two"),
    ("10a", "bias %LV != 0 (p.p.)", 105, 0.9, -0.3, 2.2, 0, "two"),
    ("10a", "S3 - S2 width < 0 (alpha 0.10, ml) [~1641]", 105, 3.2, 1.9, 4.5, 0, "less"),
    ("10b", "B - A (deg), lockbox [~1890]", 12, -0.92, -2.54, 0.51, 0, "two"),
    ("10c", "kappa 5 categories > 0.60 [~1989]", 105, 0.745, 0.708, 0.781, 0.60, "greater"),
    ("10c", "kappa > 50 % > 0.60", 105, 0.606, 0.532, 0.674, 0.60, "greater"),
    ("10c-d", "nested isotonic: delta kappa50 > 0 [~2057]", 105, -0.031, -0.080, 0.017, 0, "greater"),
]


def p_value(est: float, lo: float, hi: float, null: float, claim: str) -> tuple[float, float]:
    """Normal approximation; SE from the half of the CI that faces the null (consistent with percentile CIs).

    One-sided claims were pre-registered as "the 95 % CI bound beyond the null" (one-sided 0.025), so their p is doubled
    to be read against 0.05 like the two-sided ones."""
    if claim == "two":
        half = (est - lo) if est >= null else (hi - est)
        se = max(half, 1e-12) / 1.96
        return se, float(2 * norm.sf(abs(est - null) / se))
    if claim == "greater":
        se = max(est - lo, 1e-12) / 1.96
        return se, float(min(1.0, 2 * norm.sf((est - null) / se)))
    se = max(hi - est, 1e-12) / 1.96
    return se, float(min(1.0, 2 * norm.sf((null - est) / se)))


def command_family(args) -> None:
    rows = []
    for stage, name, n, est, lo, hi, null, claim in FAMILY:
        se, p = p_value(est, lo, hi, null, claim)
        se_sym = (hi - lo) / 3.92
        rows.append({"stage": stage, "comparison": name, "n": n, "estimate": est, "ci_low": lo, "ci_high": hi,
                     "null": null, "claim": claim, "se": round(se, 5), "p_approx": p,
                     "significant_unadjusted": p < 0.05,
                     "mde80": round((norm.ppf(0.975) + norm.ppf(0.80)) * se_sym, 4)})
    frame = pd.DataFrame(rows)
    m = len(frame)
    order = np.argsort(frame.p_approx.to_numpy())
    holm = np.zeros(m, bool)
    for rank, i in enumerate(order):
        if frame.p_approx.iloc[i] <= 0.05 / (m - rank):
            holm[i] = True
        else:
            break
    frame["significant_holm"] = holm
    adjusted = np.minimum(1, np.maximum.accumulate(frame.p_approx.to_numpy()[order] * (m - np.arange(m))))
    frame.loc[frame.index[order], "p_holm"] = adjusted
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "family.csv", index=False)
    lost = frame[frame.significant_unadjusted & ~frame.significant_holm]
    atomic_write_json({"m": m, "significant_unadjusted": int(frame.significant_unadjusted.sum()),
                       "significant_holm": int(frame.significant_holm.sum()),
                       "lost_after_holm": lost.comparison.tolist(),
                       "note": "p from CIs by normal approximation; descriptive"}, OUT / "family.json")
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 100):
        print(frame[["stage", "comparison", "estimate", "ci_low", "ci_high", "p_approx", "p_holm", "significant_holm",
                     "mde80"]])
    print("m", m, "unadjusted", int(frame.significant_unadjusted.sum()), "holm", int(frame.significant_holm.sum()))
    print("lost after Holm:", lost.comparison.tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("thresholds", "kappa", "mondrian", "family"))
    args = parser.parse_args()
    {"thresholds": command_thresholds, "kappa": command_kappa, "mondrian": command_mondrian,
     "family": command_family}[args.command](args)


if __name__ == "__main__":
    main()
