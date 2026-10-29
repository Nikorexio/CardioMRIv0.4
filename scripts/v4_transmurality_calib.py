"""Stage 10c-d: endocardial scar loss -- ceiling with the expert myocardium (item 1) and fully nested calibration of
segment transmurality (item 2).

Pre-registration: JOURNAL.md, "10c-d — потеря рубца у эндокарда: потолок и калибровка трансмуральности; ПРЕДРЕГИСТРАЦИЯ".

``inner``     (GPU) masks of the 84 outer-training patients of every fold k, each predicted by the stage-5c inner cascade
              that did not see it (``cv_nested_s2026/fold_k/inner_j``; nested thresholds of fold k; detector of fold k)
              -> ``outputs/v4/transmurality/calib/inner/fold_k/<case>.npz``.
``evaluate``  (CPU) item 1: ens3 on the expert myocardium (``oracle_labels``) vs ens3, both without L2; item 2: isotonic
              map t_ref ~ t_pred fitted per fold on the inner patients (t_pred > 0; 0 stays 0), applied to the 10c main
              system (ens3 + L2) of fold k; secondary: threshold of "> 50 %" chosen on the inner patients
              -> ``outputs/v4/transmurality/calib/{segments_*.csv, report.json}``.

    python -I scripts/v4_transmurality_calib.py inner
    python -I scripts/v4_transmurality_calib.py evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import aha  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
import v4_transmurality as vt  # noqa: E402

V4 = ROOT / "outputs/v4"
NESTED = V4 / "cv_nested_s2026"
OUT = V4 / "transmurality" / "calib"
POOL = ("EMIDEC", "MyoPS")
TAUS = tuple(round(0.20 + 0.05 * i, 2) for i in range(9))


# --------------------------------------------------------------------------- inner predictions (GPU)
def command_inner(args) -> None:
    from cardiomri_gpu.scar_classifier import describe_case
    from v4_cv import detector
    from v4_ensemble_oof import setup
    from v4_nested_thresholds import load_cascade
    config, geometry, device = setup("cuda")
    recs = vt.records()
    started = time.perf_counter()
    for fold in range(5):
        folder = OUT / "inner" / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        split = json.loads((NESTED / f"fold_{fold}" / "split.json").read_text("utf-8"))
        assert not set(split["outer_split"]["heldout"]) & {c for p in split["inner_parts"] for c in p}
        th = json.loads((NESTED / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        thresholds = {"myo": float(th["myo"]), "scar": float(th["scar"])}
        crop = {"crop": detector(fold, config, device)}
        for j, part in enumerate(split["inner_parts"]):
            cascade = load_cascade(NESTED / f"fold_{fold}" / f"inner_{j}" / "models", config, device)
            for case_id in part:
                path = folder / f"{case_id}.npz"
                if path.exists() or recs.get(case_id) is None or recs[case_id].dataset not in POOL:
                    continue
                with torch.no_grad():
                    _, _, masks = describe_case(recs[case_id], crop, thresholds, geometry, device,
                                                cascades=[{"myo": cascade["myo"], "scar": cascade["scar"]}],
                                                return_masks=True)
                ref = np.load(vt.AUDIT / "masks" / f"{case_id}.npz")
                assert np.array_equal(ref["gt"], masks["gt_scar"]), case_id          # same geometry as 10c
                np.savez_compressed(path, labels=masks["labels"].astype(np.int16), myo=masks["myocardium"], inner=j)
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)


# --------------------------------------------------------------------------- segments
def patient_segments(case_id: str, meta: dict, labels, myo, gt, gt_myo, est) -> list[dict]:
    """10c main-analysis segments (fully automatic) for one prediction; arrays (S, H, W)."""
    scar = labels > 0 if labels.dtype != bool else labels
    f_ref, f_pred = vt.frames_of(gt_myo), vt.frames_of(myo | scar)
    lv_ref, lv_pred = vt.levels_of(f_ref, gt_myo), vt.levels_of(f_pred, myo | scar)
    a_ref, a_pred = vt.angles_for(f_ref, est), vt.angles_for(f_pred, est)
    if not a_ref:
        return []
    rv = aha.segment_values(f_ref, gt, lv_ref, a_ref)
    pv = aha.segment_values(f_pred, scar, lv_pred, a_pred)
    return vt.segment_rows(case_id, meta, rv, pv, lv_ref)


def load_patient(case_id: str):
    z = np.load(vt.AUDIT / "masks" / f"{case_id}.npz")
    mv = lambda a: np.moveaxis(a, -1, 0)  # noqa: E731
    return {k: mv(z[k]) for k in ("labels", "oracle_labels", "myo", "gt", "gt_myo")}


def paired(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = vt.B) -> dict:
    """Paired patient bootstrap of metric differences b - a (same patients and segments)."""
    keys = ["case_id", "segment"]
    a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    assert (a[keys].to_numpy() == b[keys].to_numpy()).all()
    stacks = []
    for t in (a, b):
        per = [vt.patient_stats(g) for _, g in t.groupby("case_id", sort=True)]
        st = {k: np.stack([p[k] for p in per]) for k in ("c5", "c2", "pres", "sums")}
        st["abs"] = np.array([p["abs"] for p in per])
        st["n"] = np.array([p["n"] for p in per], float)
        stacks.append(st)
    n = len(stacks[0]["n"])
    rng = np.random.default_rng(vt.SEED)
    idx = rng.integers(0, n, (n_boot, n))
    point = [vt.metrics({k: v.sum(0) for k, v in st.items()}) for st in stacks]
    boot = [vt.metrics({k: v[idx].sum(1) for k, v in st.items()}) for st in stacks]
    return {k: [round(float(point[1][k] - point[0][k]), 4), round(float(np.nanpercentile(boot[1][k] - boot[0][k], 2.5)), 4),
                round(float(np.nanpercentile(boot[1][k] - boot[0][k], 97.5)), 4)] for k in point[0]}


def kappa50(t_ref, t_pred, tau: float) -> float:
    br, bp = np.asarray(t_ref) > 0.5, np.asarray(t_pred) > tau
    c = np.array([[(~br & ~bp).sum(), (~br & bp).sum()], [(br & ~bp).sum(), (br & bp).sum()]], float)
    return float(vt.kappa_from_confusion(c, linear=False))


def command_evaluate(args) -> None:
    from sklearn.isotonic import IsotonicRegression
    points = json.loads((vt.OUT / "points.json").read_text("utf-8"))
    pts = pd.read_csv(vt.AUDIT / "patients.csv").set_index("case_id")
    est = {c: {int(k): v["points"] for k, v in p["seeds"]["2026"]["est"].items()} for c, p in points.items()}
    meta = {c: {"dataset": r.dataset, "fold": int(r.fold), "pathological": bool(r.has_true_scar)} for c, r in pts.iterrows()}
    main = pd.read_csv(vt.OUT / "segments.csv")
    report = {}

    # item 1: ceiling with the expert myocardium (both without L2)
    oracle = []
    for c in pts.index:
        d = load_patient(c)
        oracle.extend(patient_segments(c, meta[c], d["oracle_labels"], d["gt_myo"], d["gt"], d["gt_myo"], est[c]))
    oracle = pd.DataFrame(oracle)
    oracle.to_csv(OUT / "segments_oracle.csv", index=False)
    no_l2 = main[main.variant == "no_l2"].drop(columns="variant")
    report["item1_no_l2"] = vt.summarise(no_l2, 2000)
    report["item1_oracle_myo"] = vt.summarise(oracle, 2000)
    report["item1_oracle_minus_no_l2"] = paired(no_l2, oracle)
    d_sens = report["item1_oracle_minus_no_l2"]["sens_50"][0]
    report["item1_route"] = {"delta_sens_50": d_sens, "myocardium_bottleneck": d_sens >= 0.10}

    # item 2: fully nested calibration
    inner = []
    for fold in range(5):
        for path in sorted((OUT / "inner" / f"fold_{fold}").glob("*.npz")):
            c = path.stem
            z = np.load(path)
            d = load_patient(c)
            labels, myo = np.moveaxis(z["labels"], -1, 0), np.moveaxis(z["myo"], -1, 0)
            for row in patient_segments(c, meta[c], labels, myo, d["gt"], d["gt_myo"], est[c]):
                inner.append({**row, "outer_fold": fold})
    inner = pd.DataFrame(inner)
    inner.to_csv(OUT / "segments_inner.csv", index=False)
    prim = main[main.variant == "primary"].drop(columns="variant").copy()
    cal, thr, maps = prim.copy(), prim.copy(), {}
    for fold in range(5):
        tr = inner[(inner.outer_fold == fold) & (inner.t_pred > 0)]
        assert not set(tr.case_id) & set(prim[prim.fold == fold].case_id)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(tr.t_pred, tr.t_ref)
        sel = (cal.fold == fold) & (cal.t_pred > 0)
        cal.loc[sel, "t_pred"] = iso.predict(cal.loc[sel, "t_pred"])
        grid = np.linspace(0, 1, 11)
        maps[fold] = {"x": grid.round(2).tolist(), "f": np.round(iso.predict(grid), 3).tolist(),
                      "inner_patients": int(inner[inner.outer_fold == fold].case_id.nunique())}
        tin = inner[inner.outer_fold == fold]
        best = max(TAUS, key=lambda t: kappa50(tin.t_ref, tin.t_pred, t))
        maps[fold]["tau"] = best
        # threshold variant: rescale so that tau maps to 0.5 for the "> 50 %" decision only
        selt = thr.fold == fold
        thr.loc[selt, "t_pred"] = np.where(thr.loc[selt, "t_pred"] > best, np.maximum(thr.loc[selt, "t_pred"], 0.5001),
                                           np.minimum(thr.loc[selt, "t_pred"], 0.5))
    cal.to_csv(OUT / "segments_calibrated.csv", index=False)
    report["item2_maps"] = maps
    report["item2_inner_uncalibrated"] = vt.summarise(inner.drop(columns="outer_fold"), 1000)
    report["item2_primary"] = vt.summarise(prim, 2000)
    report["item2_isotonic"] = vt.summarise(cal, 2000)
    report["item2_isotonic_minus_primary"] = paired(prim, cal)
    d = report["item2_isotonic_minus_primary"]
    fp = report["item2_isotonic"]["normals_false_scar_segments"][0]
    report["item2_claim"] = {"kappa50_ci_gt_0": d["kappa_50"][1] > 0, "kappa5_low_gt_-0.02": d["kappa_w5"][1] > -0.02,
                             "normals_fp_not_more": fp <= report["item2_primary"]["normals_false_scar_segments"][0]}
    report["item2_claim"]["helps"] = all(report["item2_claim"].values())
    pthr = paired(prim, thr)
    report["item2_threshold_minus_primary"] = {k: pthr[k] for k in ("kappa_50", "sens_50", "spec_50")}
    atomic_write_json(report, OUT / "report.json")
    keys = ("kappa_w5", "kappa_50", "sens_50", "spec_50", "icc_t", "mae_t")
    for k in ("item1_no_l2", "item1_oracle_myo", "item2_inner_uncalibrated", "item2_primary", "item2_isotonic"):
        print(k, {q: report[k][q] for q in keys})
    for k in ("item1_oracle_minus_no_l2", "item1_route", "item2_isotonic_minus_primary", "item2_claim",
              "item2_threshold_minus_primary", "item2_maps"):
        print(k, json.dumps(report[k] if k != "item1_oracle_minus_no_l2" and k != "item2_isotonic_minus_primary"
                            else {q: report[k][q] for q in keys}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inner")
    sub.add_parser("evaluate")
    args = parser.parse_args()
    {"inner": command_inner, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
