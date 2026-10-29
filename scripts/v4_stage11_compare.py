"""Stage 11b / 11c: primary comparisons against ens3 and, for 11c-T, the AHA transmurality endpoints (CPU).

Pre-registration: JOURNAL.md, "этап 11b … ПРЕДРЕГИСТРАЦИЯ" and "этап 11c … ПРЕДРЕГИСТРАЦИЯ до кода".

Reads ``outputs/v4/ensemble_oof/summary_<name>_vs_ens3.json`` (``v4_ensemble_oof.py compare-pair``) and, for
``trans_ens3``, ``outputs/v4/transmurality/{segments.csv, trans_ens3/segments.csv}`` (primary variant): paired patient
bootstrap of the differences of kappa_w5, kappa_50, sensitivity / specificity "> 50 %".  Holm over the primary endpoints of
each stage.  Output: ``outputs/v4/stage11/report.json``.

    python -I scripts/v4_stage11_compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardiomri_gpu.aha import category  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "stage11"
B, SEED = 10_000, 2026
K = 5
W = 1 - np.abs(np.subtract.outer(range(K), range(K))) / (K - 1)


def kappa(counts: np.ndarray, weighted: bool) -> float:
    o = counts / counts.sum()
    e = np.outer(o.sum(1), o.sum(0))
    w = W if weighted else np.eye(len(o))
    return float(((w * o).sum() - (w * e).sum()) / (1 - (w * e).sum()))


def endpoints(cube: np.ndarray, cube50: np.ndarray) -> dict:
    c, c50 = cube.sum(0), cube50.sum(0)
    return {"kappa_w5": kappa(c, True), "kappa_50": kappa(c50, False),
            "sens_50": float(c50[1, 1] / c50[1].sum()), "spec_50": float(c50[0, 0] / c50[0].sum())}


def cubes(seg: pd.DataFrame, patients: list[str]) -> tuple[np.ndarray, np.ndarray]:
    idx = {c: i for i, c in enumerate(patients)}
    r, p = category(seg.t_ref.to_numpy()), category(seg.t_pred.to_numpy())
    i = seg.case_id.map(idx).to_numpy()
    cube = np.zeros((len(patients), K, K))
    np.add.at(cube, (i, r, p), 1)
    cube50 = np.zeros((len(patients), 2, 2))
    np.add.at(cube50, (i, (seg.t_ref.to_numpy() > 0.5).astype(int), (seg.t_pred.to_numpy() > 0.5).astype(int)), 1)
    return cube, cube50


def aha_paired(name: str, dataset: str | None = None) -> dict:
    base = pd.read_csv(V4 / "transmurality/segments.csv")
    alt = pd.read_csv(V4 / "transmurality" / name / "segments.csv")
    base, alt = base[base.variant == "primary"], alt[alt.variant == "primary"]
    if dataset is not None:                      # stage 11a: MyoPS only
        base, alt = base[base.dataset == dataset], alt[alt.dataset == dataset]
    key = ["case_id", "segment"]
    merged = base.merge(alt, on=key, suffixes=("_b", "_a"))
    assert len(merged) == len(base) == len(alt), (len(merged), len(base), len(alt))
    assert np.allclose(merged.t_ref_b, merged.t_ref_a)
    patients = sorted(merged.case_id.unique())
    cb = cubes(merged.rename(columns={"t_ref_b": "t_ref", "t_pred_b": "t_pred"}), patients)
    ca = cubes(merged.rename(columns={"t_ref_b": "t_ref", "t_pred_a": "t_pred"}).drop(columns=["t_pred_b"]), patients)
    point_b, point_a = endpoints(*cb), endpoints(*ca)
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in point_b}
    for _ in range(B):
        i = rng.integers(0, len(patients), len(patients))
        eb, ea = endpoints(cb[0][i], cb[1][i]), endpoints(ca[0][i], ca[1][i])
        for k in draws:
            draws[k].append(ea[k] - eb[k])
    return {k: {"ens3": round(point_b[k], 4), name: round(point_a[k], 4),
                "delta": [round(point_a[k] - point_b[k], 4), round(float(np.percentile(draws[k], 2.5)), 4),
                          round(float(np.percentile(draws[k], 97.5)), 4)]} for k in point_b}


def p_two_sided(ci: list[float]) -> float:
    est, lo, hi = ci
    se = max((est - lo) if est >= 0 else (hi - est), 1e-12) / 1.96
    return float(2 * norm.sf(abs(est) / se))


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    m, out, running = len(ps), {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, ps[k] * (m - rank)))
        out[k] = round(running, 4)
    return out


def stage_11a() -> dict:
    """aux_ens3 against ens3: primary on MyoPS (scar path raw, scar + L2), EMIDEC non-inferiority, control aux_off."""
    path = V4 / "ensemble_oof" / "summary_aux_ens3_vs_ens3.json"
    if not path.exists():
        return {"aux_ens3": "missing"}
    s = json.loads(path.read_text("utf-8"))
    my, em = s["paired"]["MyoPS: aux_ens3-ens3"], s["paired"]["EMIDEC: aux_ens3-ens3"]
    ps = {f"MyoPS/{m}": p_two_sided(my[m]) for m in ("dice_scar_path_raw", "dice_scar_all_l2")}
    block = {"means": {c: s["means"][c] for c in ("MyoPS", "EMIDEC", "EMIDEC+MyoPS")},
             "paired": {c: s["paired"][f"{c}: aux_ens3-ens3"] for c in ("MyoPS", "EMIDEC", "EMIDEC+MyoPS")},
             "useful_myops": bool(my["dice_scar_path_raw"][1] > 0 or my["dice_scar_all_l2"][1] > 0),
             "emidec_not_worse": bool(em["dice_scar_all_l2"][1] > -0.02 and em["dice_myo"][1] > -0.005),
             "p_approx": {k: round(v, 4) for k, v in ps.items()}, "p_holm": holm(ps)}
    off = V4 / "ensemble_oof" / "summary_aux_ens3_vs_aux_off_ens3.json"
    if off.exists():
        o = json.loads(off.read_text("utf-8"))
        block["aux_minus_aux_off"] = {c: o["paired"][f"{c}: aux_ens3-aux_off_ens3"] for c in ("MyoPS", "EMIDEC")}
    if (V4 / "transmurality/aux_ens3/segments.csv").exists():
        block["aha_myops"] = aha_paired("aux_ens3", "MyoPS")
        block["aha_all"] = aha_paired("aux_ens3")
    return block


def stage_11e() -> dict:
    """dsoft_ens3 against ens3 (primary, Holm over 2) and against edl_ens3 (effect of the soft target)."""
    path = V4 / "ensemble_oof" / "summary_dsoft_ens3_vs_ens3.json"
    if not path.exists():
        return {"dsoft_ens3": "missing"}
    s = json.loads(path.read_text("utf-8"))
    pair = s["paired"]["EMIDEC+MyoPS: dsoft_ens3-ens3"]
    ps = {m: p_two_sided(pair[m]) for m in ("dice_scar_path_raw", "dice_scar_all_l2")}
    block = {"means": s["means"]["EMIDEC+MyoPS"], "paired": pair,
             "by_dataset": {c: s["paired"][f"{c}: dsoft_ens3-ens3"] for c in ("EMIDEC", "MyoPS")},
             "useful": bool(pair["dice_scar_path_raw"][1] > 0 or pair["dice_scar_all_l2"][1] > 0),
             "p_approx": {k: round(v, 4) for k, v in ps.items()}, "p_holm": holm(ps)}
    edl = V4 / "ensemble_oof" / "summary_dsoft_ens3_vs_edl_ens3.json"
    if edl.exists():
        block["vs_edl_ens3"] = json.loads(edl.read_text("utf-8"))["paired"]["EMIDEC+MyoPS: dsoft_ens3-edl_ens3"]
    if (V4 / "transmurality/dsoft_ens3/segments.csv").exists():
        block["aha"] = aha_paired("dsoft_ens3")
    band = V4 / "dsoft_band" / "report.json"
    if band.exists():
        block["ambiguity_band"] = json.loads(band.read_text("utf-8"))
    return block


def main() -> None:
    report = {}
    for stage, names in (("11b", ("pre_ens3",)), ("11c", ("trans_ens3", "band_ens3"))):
        block, ps = {}, {}
        for name in names:
            path = V4 / "ensemble_oof" / f"summary_{name}_vs_ens3.json"
            if not path.exists():
                block[name] = "missing"
                continue
            s = json.loads(path.read_text("utf-8"))
            pair = s["paired"][f"EMIDEC+MyoPS: {name}-ens3"]
            block[name] = {"means": s["means"]["EMIDEC+MyoPS"], "paired": pair,
                           "by_dataset": {c: s["paired"][f"{c}: {name}-ens3"] for c in ("EMIDEC", "MyoPS")},
                           "useful": bool(pair["dice_scar_path_raw"][1] > 0 or pair["dice_scar_all_l2"][1] > 0),
                           "myo_not_worse": bool(pair["dice_myo"][1] > -0.005)}
            for metric in ("dice_scar_path_raw", "dice_scar_all_l2"):
                ps[f"{name}/{metric}"] = p_two_sided(pair[metric])
        block["p_approx"] = {k: round(v, 4) for k, v in ps.items()}
        block["p_holm"] = holm(ps) if ps else {}
        report[stage] = block
    if (V4 / "transmurality/trans_ens3/segments.csv").exists():
        aha = aha_paired("trans_ens3")
        report["11c"]["trans_ens3_aha"] = aha
        report["11c"]["trans_fixes_depth"] = bool(aha["sens_50"]["delta"][1] > 0 and aha["kappa_w5"]["delta"][1] > -0.02)
    report["11a"] = stage_11a()
    report["11e"] = stage_11e()
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
