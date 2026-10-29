"""Ablation 'v4 without CMR-MULTI' against v4_base and v1 (pre-registration: JOURNAL.md 2026-10-16).

On the 105 EMIDEC + MyoPS out-of-fold patients, metrics averaged over seeds 2026-2028 per patient:
(1) nocmr - v4_base = effect of the CMR-MULTI data; (2) nocmr - v1 = effect of detector v2 + preprocessing
at equal data.  Raw cascade output and with the L2 (A) filter.  Descriptive: the 35 CMR-MULTI OOF cases.

    python -I scripts/v4_compare_ablation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiomri_gpu import paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "outputs/v4"
V032 = paths.get("v032_root") / "outputs"
SEEDS = (2026, 2027, 2028)
V1_RAW = {2026: V032 / "cv_freq", 2027: V032 / "review/seeds/s2027", 2028: V032 / "review/seeds/s2028"}
V1_L2 = {2026: V032 / "main_ens", 2027: V032 / "review/seeds/s2027_features",
         2028: V032 / "review/seeds/s2028_features"}
KEYS = ["case_id", "dataset", "pathological"]


def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def raw(run: str) -> pd.DataFrame:
    frames = [pd.read_csv(V4 / f"{run}_s{s}" / "oof_scores.csv").assign(seed=s) for s in SEEDS]
    f = pd.concat(frames, ignore_index=True)
    return f.assign(pathological=f.case_group == "pathological")


def raw_v1() -> pd.DataFrame:
    frames = []
    for s in SEEDS:
        f = pd.concat([pd.read_csv(V1_RAW[s] / f"fold_{k}" / "scores.csv") for k in range(5)])
        frames.append(f[(f.cohort == "oof") & (f.variant == "raw")].assign(seed=s))
    f = pd.concat(frames, ignore_index=True)
    return f.assign(pathological=f.case_group == "pathological")


def l2_tables() -> dict[str, pd.Series]:
    out = {}
    nocmr = pd.read_csv(V4 / "scar_filter/nocmr_patient_dice.csv")
    out["nocmr"] = nocmr[nocmr.method == "nocmr+l2_A"]
    base = pd.read_csv(V4 / "scar_filter/oof_patient_dice.csv")
    out["v4_base"] = base[base.method == "base+l2_A"]
    v1 = pd.concat([pd.read_csv(V1_L2[s] / "oof_patient_dice.csv").assign(seed=s) for s in SEEDS])
    out["v1"] = v1.rename(columns={"l2_A": "dice"})
    return {k: v.assign(pathological=v.has_true_scar.astype(bool))
            .groupby(KEYS).dice.mean() for k, v in out.items()}


def main() -> None:
    result: dict = {"raw": {}, "l2": {}, "cmr_multi_oof": {}}
    systems = {"nocmr": raw("cv_nocmr"), "v4_base": raw("cv_base"), "v1": raw_v1()}
    em = {k: v[v.dataset.isin(["EMIDEC", "MyoPS"])].groupby(KEYS)[
        ["dice_myo", "dice_scar", "scar_pred_nonempty"]].mean() for k, v in systems.items()}
    for name, frame in em.items():
        path = frame.index.get_level_values("pathological")
        result["raw"][name] = {
            "dice_myo": round(frame.dice_myo.mean(), 4),
            "dice_scar_path": round(frame.dice_scar[path].mean(), 4),
            "dice_scar_path_EMIDEC": round(frame.dice_scar[path & (frame.index.get_level_values("dataset") == "EMIDEC")].mean(), 4),
            "dice_scar_path_MyoPS": round(frame.dice_scar[path & (frame.index.get_level_values("dataset") == "MyoPS")].mean(), 4),
            "fp_rate_normals": round(frame.scar_pred_nonempty[~path].mean(), 4)}
    for a, b in (("nocmr", "v4_base"), ("nocmr", "v1")):
        x, y = em[a].align(em[b], join="inner")
        assert len(x) == 105, len(x)
        path = x.index.get_level_values("pathological")
        ds = x.index.get_level_values("dataset")
        result["raw"][f"{a}-{b}"] = {
            "dice_myo": bootstrap((x.dice_myo - y.dice_myo).to_numpy()),
            "dice_scar_path": bootstrap((x.dice_scar - y.dice_scar)[path].to_numpy()),
            "dice_scar_path_EMIDEC": bootstrap((x.dice_scar - y.dice_scar)[path & (ds == "EMIDEC")].to_numpy()),
            "dice_scar_path_MyoPS": bootstrap((x.dice_scar - y.dice_scar)[path & (ds == "MyoPS")].to_numpy()),
            "fp_rate_normals": bootstrap((x.scar_pred_nonempty - y.scar_pred_nonempty)[~path].to_numpy())}
    l2 = l2_tables()
    l2 = {k: v[v.index.get_level_values("dataset").isin(["EMIDEC", "MyoPS"])] for k, v in l2.items()}
    for name, series in l2.items():
        path = series.index.get_level_values("pathological")
        result["l2"][name] = {"dice_scar_all": round(series.mean(), 4),
                              "dice_scar_path": round(series[path].mean(), 4),
                              "dice_scar_normal": round(series[~path].mean(), 4)}
    for a, b in (("nocmr", "v4_base"), ("nocmr", "v1")):
        x, y = l2[a].align(l2[b], join="inner")
        assert len(x) == 105, len(x)
        path = x.index.get_level_values("pathological")
        ds = x.index.get_level_values("dataset")
        result["l2"][f"{a}-{b}"] = {"dice_scar_all": bootstrap((x - y).to_numpy()),
                                    "dice_scar_path": bootstrap((x - y)[path].to_numpy()),
                                    "MyoPS": bootstrap((x - y)[ds == "MyoPS"].to_numpy())}
    # descriptive: CMR-MULTI OOF cases -- unseen set for nocmr, in-distribution for v4_base
    for name in ("nocmr", "v4_base"):
        f = systems[name][systems[name].dataset == "CMR-MULTI-LGE"]
        g = f.groupby(KEYS)[["dice_myo", "hd95_myo", "dice_scar", "scar_pred_nonempty"]].mean()
        path = g.index.get_level_values("pathological")
        result["cmr_multi_oof"][name] = {"dice_myo": round(g.dice_myo.mean(), 4),
                                         "hd95_myo": round(g.hd95_myo.mean(), 2),
                                         "dice_scar_path_raw": round(g.dice_scar[path].mean(), 4),
                                         "fp_rate_normals_raw": round(g.scar_pred_nonempty[~path].mean(), 4)}
    nc = pd.read_csv(V4 / "scar_filter/nocmr_patient_dice.csv")
    nc = nc[(nc.dataset == "CMR-MULTI-LGE") & (nc.method == "nocmr+l2_A")]
    result["cmr_multi_oof"]["nocmr+l2_A_dice_scar_all"] = round(nc.groupby("case_id").dice.mean().mean(), 4)
    base = pd.read_csv(V4 / "scar_filter/oof_patient_dice.csv")
    base = base[(base.dataset == "CMR-MULTI-LGE") & (base.method == "base+l2_A")]
    result["cmr_multi_oof"]["v4_base+l2_A_dice_scar_all"] = round(base.groupby("case_id").dice.mean().mean(), 4)
    out = V4 / "compare_ablation"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
