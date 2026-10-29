"""Stage 10c: scar transmurality per AHA segment (segments from the RV insertion points of model A) on the OOF patients.

Pre-registration: JOURNAL.md, "этап 10c — ПРЕДРЕГИСТРАЦИЯ" + "10c — решения по предрегистрации; ОКОНЧАТЕЛЬНАЯ".

``points``    (GPU) G2 insertion points of model A for the 105 OOF patients (EMIDEC 80 + MyoPS 25), out of sample:
              EMIDEC and MyoPS fold 4 -- ``final_A/seed_*``; MyoPS folds 0-3 -- the development fold models ``it3/fold_k``.
              ROI points mapped to the source grid -> ``outputs/v4/transmurality/points.json``.
``evaluate``  (CPU) segments, transmurality, agreement with the expert (ens3 + L2 masks of ``outputs/v4/error_audit``)
              -> ``outputs/v4/transmurality/{segments.csv, report.json}``.

    python -I scripts/v4_transmurality.py points
    python -I scripts/v4_transmurality.py evaluate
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
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import aha, polar, rv_insertion as rvi  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import load_case, manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.geometry import centred_window, window_to_source  # noqa: E402

V4 = ROOT / "outputs/v4"
AUDIT = V4 / "error_audit"
OUT = V4 / "transmurality"
SEEDS = (2026, 2027, 2028)
B, SEED = 10_000, 2026
KAPPA_GATE = 0.60


def records() -> dict:
    from v4_cv import MANIFEST
    return {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}


# --------------------------------------------------------------------------- points (GPU)
@torch.no_grad()
def command_points(args) -> None:
    import v4_rv_model as m
    from cardiomri_gpu.config import load_config
    from cardiomri_gpu.coupling import set_coupling
    set_coupling("standard")
    m.CONTEXT = 0
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = m.geometry_of(config)
    pts = pd.read_csv(AUDIT / "patients.csv")
    recs = records()
    nets = {("A", s): m.load_final("A", s, device) for s in SEEDS}
    for k in m.DEV_FOLDS:
        net = m.build_net().to(device)
        net.load_state_dict(torch.load(m.OUT / "it3" / f"fold_{k}.pt", weights_only=True))
        nets[("it3", k)] = net.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, r in enumerate(pts.itertuples()):
        record = recs[r.case_id]
        fold = int(record.fold)
        _, _, spacing = load_case(record, "cpu")
        spacing = [float(v) for v in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
        entry = {"dataset": record.dataset, "fold": fold, "spacing": spacing[:2], "seeds": {}}
        for seed in SEEDS:
            if record.dataset == "MyoPS" and fold in m.DEV_FOLDS:
                key, source = ("it3", fold), f"it3/fold_{fold}"
            else:
                key, source = ("A", seed), f"final_A/seed_{seed}"
            case = m.case_estimates(record, nets[key], fold, config, geometry, device, with_labels=False)
            window = centred_window(case["centre"][0], case["centre"][1], spacing[:2], m.ROI_MM, m.ROI_PX)
            est = {int(s): {"points": [list(window_to_source(window, y, x)) for y, x in e["points"]],
                            "source": e["source"]} for s, e in case["est"].items()}
            entry["seeds"][str(seed)] = {"model": source, "est": est}
        out[r.case_id] = entry
        print(f"{i + 1}/{len(pts)} {r.case_id}: {len(entry['seeds']['2026']['est'])} slices", flush=True)
    atomic_write_json(out, OUT / "points.json")


# --------------------------------------------------------------------------- geometry per patient
def frames_of(myo: np.ndarray) -> list:
    """``myo`` (S, H, W) -> slice frames (None without myocardium)."""
    return [polar.slice_frame(myo[s].astype(np.float32)) for s in range(myo.shape[0])]


def cavity_area(myo2d: np.ndarray) -> float:
    mask = polar._largest_component(myo2d)
    return float((ndimage.binary_fill_holes(mask) & ~mask).sum())


def levels_of(frames: list, myo: np.ndarray) -> dict[int, str]:
    sl = [s for s, f in enumerate(frames) if f is not None]
    if not sl:
        return {}
    first = aha.basal_first([cavity_area(myo[s]) for s in sl]) if len(sl) >= 3 else True
    return dict(zip(sl, aha.slice_levels(len(sl), first)))


def nearest_points(est: dict, s: int):
    if not est:
        return None
    if s in est:
        return est[s]
    return est[min(est, key=lambda t: abs(t - s))]


def angles_for(frames: list, est: dict) -> dict[int, tuple[float, float]]:
    out = {}
    for s, f in enumerate(frames):
        if f is None:
            continue
        p = nearest_points(est, s)
        if p is not None:
            out[s] = (aha.point_angle(p[0], f.centre), aha.point_angle(p[1], f.centre))
    return out


def gt_rv_points(record, gt_myo: np.ndarray, spacing) -> dict[int, list]:
    """Reference insertion points of the rule (3 mm) on the GT RV + GT myocardium, source grid (MyoPS)."""
    from v4_rv_points import rv_mask
    set_pad_mode("masked")
    _, label, _ = load_case(record, "cpu")
    rv = rv_mask(label, record.dataset).numpy()
    out = {}
    for s in range(gt_myo.shape[0]):
        if gt_myo[s].any():
            ins = rvi.insertion_points(gt_myo[s], rv[s], float(spacing[0]))
            if ins is not None:
                out[s] = [list(p) for p in ins.points_yx]
    return out


def orientation_check(record, frames: list, est: dict, myo: np.ndarray) -> dict:
    """MyoPS (patient orientation in the affine): does the named anterior point lie more anterior-superior than the
    inferior one, and is the cavity-area base side the side opposite the apex direction (left-anterior-inferior)?"""
    import nibabel as nib
    affine = nib.load(str(record.image)).affine
    world = lambda y, x, s: affine @ np.array([y, x, s, 1.0])  # noqa: E731  (array axes: dim0, dim1, slice)
    ant_ok = []
    for s, f in enumerate(frames):
        p = nearest_points(est, s) if f is not None else None
        if p is None:
            continue
        a = [aha.point_angle(q, f.centre) for q in p]
        ant, _ = aha.name_points(*a)
        pa, pi = (p[0], p[1]) if a[0] == ant else (p[1], p[0])
        d = world(*pa, s)[:3] - world(*pi, s)[:3]
        ant_ok.append(bool(d[1] + d[2] > 0))                  # RAS: +A, +S
    sl = [s for s, f in enumerate(frames) if f is not None]
    base_ok = None
    if len(sl) >= 3:
        apex_dir = np.array([-1.0, 1.0, -1.0]) / math.sqrt(3)  # RAS: left, anterior, inferior
        c = [world(*frames[s].centre, s)[:3] @ apex_dir for s in (sl[0], sl[-1])]
        affine_first = bool(c[0] < c[1])                      # the first slice is farther from the apex
        base_ok = affine_first == aha.basal_first([cavity_area(myo[s]) for s in sl])
    return {"anterior_ok": float(np.mean(ant_ok)) if ant_ok else None, "base_ok": base_ok}


# --------------------------------------------------------------------------- statistics
def kappa_from_confusion(c: np.ndarray, linear: bool = True) -> np.ndarray:
    """Cohen's kappa of (..., K, K) confusion matrices (linear weights, or unweighted with ``linear=False``)."""
    k = c.shape[-1]
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = np.abs(i - j) / (k - 1) if linear else (i != j).astype(float)
    n = c.sum((-1, -2))
    obs = (c * w).sum((-1, -2)) / n
    exp = ((c.sum(-1)[..., :, None] * c.sum(-2)[..., None, :]) * w).sum((-1, -2)) / n ** 2
    return 1 - obs / exp


def icc_from_sums(s: np.ndarray) -> np.ndarray:
    """ICC(A,1) of two raters from per-sample sums ``[n, Σx, Σy, Σx², Σy², Σxy]`` (last axis)."""
    n, sx, sy, sxx, syy, sxy = (s[..., q] for q in range(6))
    grand = (sx + sy) / (2 * n)
    ss_rows = 0.5 * (sxx + syy + 2 * sxy) - 2 * n * grand ** 2
    ss_cols = n * ((sx / n - grand) ** 2 + (sy / n - grand) ** 2)
    ss_err = sxx + syy - 2 * n * grand ** 2 - ss_rows - ss_cols
    msr, msc, mse = ss_rows / (n - 1), ss_cols, ss_err / (n - 1)
    return (msr - mse) / (msr + mse + 2 * (msc - mse) / n)


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(icc_from_sums(np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])))


def patient_stats(g: pd.DataFrame) -> dict:
    cr, cp = aha.category(g.t_ref), aha.category(g.t_pred)
    c5 = np.zeros((5, 5))
    np.add.at(c5, (cr, cp), 1)
    br, bp = g.t_ref > 0.5, g.t_pred > 0.5
    pr, pp = g.t_ref >= 0.01, g.t_pred >= 0.01
    c2 = np.array([[(~br & ~bp).sum(), (~br & bp).sum()], [(br & ~bp).sum(), (br & bp).sum()]], float)
    x, y = g.t_ref.to_numpy(float), g.t_pred.to_numpy(float)
    return {"c5": c5, "c2": c2, "pres": np.array([(pr & pp).sum(), pr.sum(), (~pr & ~pp).sum(), (~pr).sum()], float),
            "sums": np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]),
            "abs": float(np.abs(x - y).sum()), "n": len(x),
            "n50_ref": int(br.sum()), "n50_pred": int(bp.sum()), "nscar_ref": int(pr.sum()), "nscar_pred": int(pp.sum())}


def metrics(st: dict) -> dict:
    c2 = st["c2"]
    pres = st["pres"]
    return {"kappa_w5": kappa_from_confusion(st["c5"]), "kappa_50": kappa_from_confusion(c2, linear=False),
            "sens_50": c2[..., 1, 1] / c2[..., 1, :].sum(-1), "spec_50": c2[..., 0, 0] / c2[..., 0, :].sum(-1),
            "sens_scar": pres[..., 0] / pres[..., 1], "spec_scar": pres[..., 2] / pres[..., 3],
            "icc_t": icc_from_sums(st["sums"]), "mae_t": st["abs"] / st["n"]}


def summarise(table: pd.DataFrame, n_boot: int = B) -> dict:
    """Pooled segment metrics with a patient bootstrap, patient-level count ICCs, normals' false-scar segments."""
    per = [patient_stats(g) for _, g in table.groupby("case_id", sort=True)]
    stack = {k: np.stack([p[k] for p in per]) for k in ("c5", "c2", "pres", "sums")}
    stack["abs"] = np.array([p["abs"] for p in per])
    stack["n"] = np.array([p["n"] for p in per], float)
    total = {k: v.sum(0) for k, v in stack.items()}
    point = metrics(total)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(per), (n_boot, len(per)))
    boot = metrics({k: v[idx].sum(1) for k, v in stack.items()})
    out = {k: [round(float(point[k]), 4), round(float(np.nanpercentile(boot[k], 2.5)), 4),
               round(float(np.nanpercentile(boot[k], 97.5)), 4)] for k in point}
    n50 = np.array([[p["n50_ref"], p["n50_pred"]] for p in per], float)
    nsc = np.array([[p["nscar_ref"], p["nscar_pred"]] for p in per], float)
    for name, arr in (("patients_n50", n50), ("patients_nscar", nsc)):
        draws = [icc_a1(arr[i, 0], arr[i, 1]) for i in idx[:2000]]
        out[f"icc_{name}"] = [round(icc_a1(arr[:, 0], arr[:, 1]), 4), round(float(np.nanpercentile(draws, 2.5)), 4),
                              round(float(np.nanpercentile(draws, 97.5)), 4)]
        out[f"mean_{name}"] = [round(float(arr[:, 0].mean()), 2), round(float(arr[:, 1].mean()), 2)]
    out["patients"] = len(per)
    out["segments"] = int(len(table))
    out["pred_missing_segments"] = int(table.pred_missing.sum())
    norm = table[~table.pathological]
    out["normals_false_scar_segments"] = [int((norm.t_pred >= 0.01).sum()), int(len(norm))]
    out["confusion_5"] = total["c5"].astype(int).tolist()
    return out


# --------------------------------------------------------------------------- evaluate
def segment_rows(case_id: str, meta: dict, ref_vals: dict, pred_vals: dict, levels_ref: dict) -> list[dict]:
    have = {g for lv in set(levels_ref.values()) for g in aha.SEGMENTS[lv]}
    rows = []
    for g in sorted(have):
        rows.append({"case_id": case_id, **meta, "segment": g,
                     "level": next(lv for lv, segs in aha.SEGMENTS.items() if g in segs),
                     "t_ref": ref_vals.get(g, 0.0), "t_pred": pred_vals.get(g, 0.0), "pred_missing": g not in pred_vals})
    return rows


def command_evaluate(args) -> None:
    import scar_classifier as sc
    from cardiomri_gpu.scar_classifier import FEATURES, patient_dice
    from v4_scar_filter import outer_keep
    global AUDIT, OUT
    points = json.loads((OUT / "points.json").read_text("utf-8"))
    if args.ensemble != "ens3":            # stage 11c: masks of another ensemble (v4_error_audit.py --ensemble NAME)
        AUDIT, OUT = AUDIT / args.ensemble, OUT / args.ensemble
        OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(AUDIT / "patients.csv")
    comps = pd.read_csv(AUDIT / "components_ens3.csv")
    sc.COLUMNS = list(FEATURES)
    keep, _ = outer_keep(comps, pts, "l2_A")
    if args.ensemble == "ens3":
        assert abs(patient_dice(comps, pts, keep).mean() - 0.6975) < 5e-4
    kept = comps[keep].groupby("case_id")["component"].apply(list).to_dict()
    recs = records()
    rows, checks, skipped, orient = [], [], [], []
    fixed_store: dict[str, list] = {}
    cache = {}
    for r in pts.itertuples():
        z = np.load(AUDIT / "masks" / f"{r.case_id}.npz")
        mv = lambda a: np.moveaxis(a, -1, 0)  # noqa: E731  (H, W, S) -> (S, H, W)
        labels, myo, gt, gt_myo = mv(z["labels"]), mv(z["myo"]), mv(z["gt"]), mv(z["gt_myo"])
        scar = np.isin(labels, kept.get(r.case_id, []))
        raw = labels > 0
        p = points[r.case_id]
        est = {s: {int(k): v["points"] for k, v in p["seeds"][str(s)]["est"].items()} for s in SEEDS}
        f_ref, f_pred, f_raw = frames_of(gt_myo), frames_of(myo | scar), frames_of(myo | raw)
        lv_ref, lv_pred, lv_raw = levels_of(f_ref, gt_myo), levels_of(f_pred, myo | scar), levels_of(f_raw, myo | raw)
        meta = {"dataset": r.dataset, "fold": int(r.fold), "pathological": bool(r.has_true_scar)}

        def add(variant, ref_ang, pred_ang, pred_levels, frames_p=f_pred, scar_p=scar, rotate=0.0):
            if not ref_ang:                                   # no insertion points for this patient: not evaluable
                skipped.append({"case_id": r.case_id, "variant": variant})
                return
            rv = aha.segment_values(f_ref, gt, lv_ref, ref_ang)
            pv = aha.segment_values(frames_p, scar_p, pred_levels, pred_ang, rotate)
            rows.extend({**x, "variant": variant} for x in segment_rows(r.case_id, meta, rv, pv, lv_ref))

        a_ref = {s: angles_for(f_ref, est[s]) for s in SEEDS}
        a_pred = {s: angles_for(f_pred, est[s]) for s in SEEDS}
        add("primary", a_ref[2026], a_pred[2026], lv_pred)
        add("shared_levels", a_ref[2026], a_pred[2026], {s: lv for s, lv in lv_ref.items() if f_pred[s] is not None})
        add("no_l2", a_ref[2026], angles_for(f_raw, est[2026]), lv_raw, f_raw, raw)
        for s in (2027, 2028):
            add(f"seed_{s}", a_ref[s], a_pred[s], lv_pred)
        for rot in (-30, -15, 15, 30):
            add(f"rotate_{rot:+d}", a_ref[2026], a_pred[2026], lv_pred, rotate=float(rot))
        # base side / anterior naming vs the affine (MyoPS has a patient orientation)
        if r.dataset == "MyoPS":
            record = recs[r.case_id]
            gpts = gt_rv_points(record, gt_myo, p["spacing"])
            for s, gp in gpts.items():                         # mapping check: model vs rule on GT RV
                f = f_ref[s]
                if f is None:
                    continue
                mp = nearest_points(est[2026], s)
                ga = [aha.point_angle(q, f.centre) for q in gp]
                ma = [aha.point_angle(q, f.centre) for q in mp]
                st = (rvi.angular_difference(ma[0], ga[0]) + rvi.angular_difference(ma[1], ga[1])) / 2
                sw = (rvi.angular_difference(ma[1], ga[0]) + rvi.angular_difference(ma[0], ga[1])) / 2
                checks.append({"case_id": r.case_id, "slice": s, "err": min(st, sw), "fold": int(r.fold),
                               "in_est": s in est[2026]})
            g_ref = angles_for(f_ref, gpts)
            orient.append({"case_id": r.case_id, **orientation_check(record, f_ref, est[2026], gt_myo)})
            add("myops_gt_rv_ref", g_ref, a_pred[2026], lv_pred)
            for s, f in enumerate(f_pred):
                if f is not None and s in a_pred[2026]:
                    fixed_store.setdefault("MyoPS", []).append(aha.name_points(*a_pred[2026][s]))
            cache[r.case_id] = (meta, gt, scar, f_ref, f_pred, lv_ref, lv_pred, g_ref)
    # fixed-angle baseline (MyoPS): circular mean of the model's anterior / inferior angles over the dataset
    ang = np.radians(np.array(fixed_store["MyoPS"]))
    fixed = [float(np.degrees(np.arctan2(np.sin(ang[:, k]).mean(), np.cos(ang[:, k]).mean())) % 360) for k in (0, 1)]
    for case_id, (m, gt, scar, f_ref, f_pred, lv_ref, lv_pred, g_ref) in cache.items():
        if not g_ref:
            continue
        rv = aha.segment_values(f_ref, gt, lv_ref, g_ref)
        pv = aha.segment_values(f_pred, scar, lv_pred, {s: (fixed[0], fixed[1]) for s, f in enumerate(f_pred)
                                                        if f is not None})
        rows.extend({**x, "variant": "myops_gt_rv_ref_fixed_angles"} for x in segment_rows(case_id, m, rv, pv, lv_ref))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "segments.csv", index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(OUT / "mapping_check_myops.csv", index=False)
    report = {"mapping_check_myops": {"slices": int(len(chk)), "patient_mean_deg": round(float(
        chk.groupby("case_id").err.mean().mean()), 2), "median_deg": round(float(chk.err.median()), 2)},
        "fixed_angles_myops_deg": [round(v, 1) for v in fixed], "skipped_patient_variants": skipped}
    o = pd.DataFrame(orient)
    o.to_csv(OUT / "orientation_myops.csv", index=False)
    report["orientation_myops"] = {"anterior_ok_mean": round(float(o.anterior_ok.mean()), 3),
                                   "patients_anterior_ok_majority": int((o.anterior_ok > 0.5).sum()),
                                   "base_ok": [int(o.base_ok.eq(True).sum()), int(o.base_ok.notna().sum())],
                                   "patients": int(len(o))}
    prim = table[table.variant == "primary"]
    report["primary"] = summarise(prim)
    report["primary_gate"] = {"kappa_w5_good": report["primary"]["kappa_w5"][1] > KAPPA_GATE,
                              "kappa_50_good": report["primary"]["kappa_50"][1] > KAPPA_GATE}
    report["primary_by_dataset"] = {ds: summarise(g, 2000) for ds, g in prim.groupby("dataset")}
    report["primary_by_level"] = {lv: summarise(g, 2000) for lv, g in prim.groupby("level")}
    for v, g in table[table.variant != "primary"].groupby("variant"):
        report[v] = summarise(g, 2000)
    report["myops_model_points_both"] = summarise(prim[prim.dataset == "MyoPS"], 2000)
    atomic_write_json(report, OUT / "report.json")
    short = {k: {q: v[q] for q in ("kappa_w5", "kappa_50", "sens_50", "spec_50", "icc_t", "mae_t")}
             for k, v in report.items() if isinstance(v, dict) and "kappa_w5" in v}
    print(json.dumps({"mapping": report["mapping_check_myops"], "gate": report["primary_gate"], **short}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("points")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--ensemble", default="ens3",
                    help="masks of outputs/v4/error_audit[/<name>]; output to outputs/v4/transmurality[/<name>]")
    args = parser.parse_args()
    {"points": command_points, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
