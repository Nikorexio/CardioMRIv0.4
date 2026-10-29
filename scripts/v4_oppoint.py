"""Stage 12a: multi-objective operating point of the post-processing (NSGA-II vs exhaustive), fully nested.

Pre-registration: JOURNAL.md, "12a — многокритериальная рабочая точка постобработки (NSGA-II); ПРЕДРЕГИСТРАЦИЯ".

Decision vector (no retraining): scar threshold t (grid 0.20-0.80 step 0.05, or the fold's validation threshold), minimum
component volume (ml), component mean-p_scar cut, component mean-u cut, transmurality threshold tau of "> 50 %".
Objectives (pooled over a patient set): scar Dice (patient mean, all patients) max, false scar segments in normal hearts
min, sensitivity and specificity of "> 50 %" max.  The myocardium threshold, ROI and RV points stay as in 10c.

``probs``   (GPU) probability maps (p_scar, p_myo, u; float16) + the base masks of the validation thresholds for
            * inner: the 84 outer-training patients of every fold k, each predicted by the 5c inner cascade that did not
              see it (``cv_nested_s2026/fold_k/inner_j``, nested thresholds of fold k, detector of fold k);
            * ens3: the 105 OOF patients (mean of ``cv_nocmr_s{2026,2027,2028}``, members' mean thresholds);
            * s2026: the 105 OOF patients of ``cv_nocmr_s2026``
            -> ``outputs/v4/oppoint/probs/{inner/fold_k, ens3, s2026}/<case>.npz``.
``cache``   (CPU) per prediction and scar threshold: components (size, overlap, mean p, mean u) and the ray hits of the
            10c transmurality (segment of the ray, component label) -> ``outputs/v4/oppoint/cache/*.pkl``.
``search``  (CPU) per outer fold: all candidates on the inner set, NSGA-II on the same set, the pre-registered selection
            rule, the outer evaluation against 10c -> ``outputs/v4/oppoint/{report.json, candidates_fold_k.csv, ...}``.

    python -I scripts/v4_oppoint.py probs
    python -I scripts/v4_oppoint.py cache
    python -I scripts/v4_oppoint.py search
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import aha  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
import v4_transmurality as vt  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "oppoint"
NESTED = V4 / "cv_nested_s2026"
SEEDS = (2026, 2027, 2028)
POOL = ("EMIDEC", "MyoPS")
T_GRID = tuple(round(0.20 + 0.05 * i, 2) for i in range(13))          # index 0 = validation threshold, 1.. = grid
MIN_ML = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
P_CUT = (0.0, 0.5, 0.6, 0.7, 0.8)
U_CUT = (math.inf, 0.35, 0.30, 0.25, 0.20, 0.15)
TAUS = tuple(round(0.25 + 0.05 * i, 2) for i in range(8))
GENES = (len(T_GRID) + 1, len(MIN_ML), len(P_CUT), len(U_CUT), len(TAUS))
TAU_BASE = TAUS.index(0.5)
DICE_TOL, SPEC_TOL = 0.01, 0.01
SENS_TARGETS = (0.70, 0.75, 0.80, 0.85, 0.90)
B, SEED = 10_000, 2026


# --------------------------------------------------------------------------- probs (GPU)
def _predict(record, cascades, crop, geometry, device):
    from cardiomri_gpu.aux_contrast import load_aux
    from cardiomri_gpu.datasets import decode_label, load_case
    from cardiomri_gpu.inference import locate_heart, predict_cascade
    image, label, spacing = load_case(record, device)
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    centre = locate_heart(image, spacing, crop, geometry["full_extent_mm"], geometry["full_size"], 0.5,
                          geometry["percentile"], geometry["roi_rule"])
    with torch.no_grad():
        pred = predict_cascade(image, spacing, cascades, centre, geometry["roi_extent_mm"], geometry["roi_size"],
                               geometry["percentile"], myo_mode=geometry["myo_mode"], aux=load_aux(record, device))
    gt_myo, gt_scar = decode_label(label, record.dataset)
    return pred, gt_myo.bool().cpu().numpy(), gt_scar.bool().cpu().numpy(), spacing


def _save(path: Path, pred, gt_myo, gt_scar, spacing, thresholds: dict, fold: int, dataset: str) -> None:
    f16 = lambda t: t.float().cpu().numpy().astype(np.float16)  # noqa: E731
    ref = np.load(vt.AUDIT / "masks" / f"{path.stem}.npz")
    assert np.array_equal(np.moveaxis(ref["gt"], -1, 0), gt_scar), path.stem          # same geometry as 10c
    np.savez_compressed(path, p_scar=f16(pred.scar), p_myo=f16(pred.myocardium), u=f16(pred.uncertainty),
                        base_scar=(pred.scar >= thresholds["scar"]).cpu().numpy(),
                        base_myo=(pred.myocardium >= thresholds["myo"]).cpu().numpy(),
                        gt=gt_scar, gt_myo=gt_myo, spacing=np.array(spacing), thr_scar=thresholds["scar"],
                        thr_myo=thresholds["myo"], fold=fold, dataset=dataset)


def command_probs(args) -> None:
    from cardiomri_gpu.datasets import manifest_records
    from v4_cv import MANIFEST, detector
    from v4_ensemble_oof import setup
    from v4_nested_thresholds import load_cascade
    from v4_scar_filter import load_fold
    config, geometry, device = setup("cuda")
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=POOL)}
    started = time.perf_counter()
    for fold in range(5):
        crop = detector(fold, config, device)
        # inner
        folder = OUT / "probs" / "inner" / f"fold_{fold}"
        folder.mkdir(parents=True, exist_ok=True)
        split = json.loads((NESTED / f"fold_{fold}" / "split.json").read_text("utf-8"))
        assert not set(split["outer_split"]["heldout"]) & {c for p in split["inner_parts"] for c in p}
        th = json.loads((NESTED / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        thresholds = {"myo": float(th["myo"]), "scar": float(th["scar"])}
        for j, part in enumerate(split["inner_parts"]):
            todo = [c for c in part if c in index and not (folder / f"{c}.npz").exists()]
            if not todo:
                continue
            cascade = load_cascade(NESTED / f"fold_{fold}" / f"inner_{j}" / "models", config, device)
            for case_id in todo:
                out = _predict(index[case_id], [{"myo": cascade["myo"], "scar": cascade["scar"]}], crop, geometry,
                               device)
                _save(folder / f"{case_id}.npz", *out, thresholds, fold, index[case_id].dataset)
            del cascade
        # outer: ens3 and s2026
        for name, members in (("ens3", [f"cv_nocmr_s{s}" for s in SEEDS]), ("s2026", ["cv_nocmr_s2026"])):
            folder = OUT / "probs" / name
            folder.mkdir(parents=True, exist_ok=True)
            fsplit = json.loads((V4 / members[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
            todo = [c for c in fsplit["heldout"] if c in index and not (folder / f"{c}.npz").exists()]
            if not todo:
                continue
            ths = [json.loads((V4 / r / f"fold_{fold}" / "thresholds.json").read_text("utf-8")) for r in members]
            thresholds = {k: float(np.mean([t[k] for t in ths])) for k in ("myo", "scar")}
            cascades = []
            for run in members:
                nets = load_fold(V4 / run, fold, config, device)
                cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
            for case_id in todo:
                out = _predict(index[case_id], cascades, crop, geometry, device)
                _save(folder / f"{case_id}.npz", *out, thresholds, fold, index[case_id].dataset)
            del cascades
        torch.cuda.empty_cache()
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    # base masks of ens3 reproduce the 10c / error-audit masks
    bad = []
    for path in sorted((OUT / "probs" / "ens3").glob("*.npz")):
        z, ref = np.load(path), np.load(vt.AUDIT / "masks" / f"{path.stem}.npz")
        if not np.array_equal(z["base_scar"], np.moveaxis(ref["labels"], -1, 0) > 0):
            bad.append(path.stem)
    print(f"ens3 base masks equal to error_audit: {105 - len(bad)}/105 {bad}", flush=True)


# --------------------------------------------------------------------------- cache (CPU)
def _rays(frame, labels2d: np.ndarray, seg: np.ndarray):
    """Ray hits of the 10c transmurality: (segment, component label) of every in-scar sample of one slice."""
    n_rays = len(frame.r_endo)
    angles = 2 * math.pi * np.arange(n_rays) / n_rays
    d = (np.arange(aha.N_SAMPLES) + 0.5) / aha.N_SAMPLES
    r = frame.r_endo[:, None] + d[None, :] * (frame.r_epi - frame.r_endo)[:, None]
    ys = frame.centre[0] + r * np.sin(angles)[:, None]
    xs = frame.centre[1] + r * np.cos(angles)[:, None]
    lab = ndimage.map_coordinates(labels2d.astype(np.float32), [ys, xs], order=0, mode="constant", cval=0.0)
    lab = np.rint(lab).astype(np.int32)
    hit = lab > 0
    return np.repeat(seg[:, None], aha.N_SAMPLES, 1)[hit].astype(np.int16), lab[hit]


def cache_entry(path: Path, est: dict) -> dict:
    z = np.load(path)
    p, u = z["p_scar"].astype(np.float32), z["u"].astype(np.float32)
    myo, gt, gt_myo = z["base_myo"], z["gt"], z["gt_myo"]
    spacing = [float(s) for s in z["spacing"]]
    unit = spacing[0] * spacing[1] * spacing[2]
    f_ref = vt.frames_of(gt_myo)
    lv_ref = vt.levels_of(f_ref, gt_myo)
    a_ref = vt.angles_for(f_ref, est)
    entry = {"case_id": path.stem, "dataset": str(z["dataset"]), "fold": int(z["fold"]), "gt_voxels": int(gt.sum()),
             "pathological": bool(gt.any()), "unit_ml": unit / 1000.0, "thr_scar": float(z["thr_scar"]),
             "evaluable": bool(a_ref), "levels": []}
    have = sorted({g for lv in set(lv_ref.values()) for g in aha.SEGMENTS[lv]}) if a_ref else []
    rv = aha.segment_values(f_ref, gt, lv_ref, a_ref) if a_ref else {}
    entry["segments"] = np.array(have, dtype=np.int16)
    entry["t_ref"] = np.array([rv.get(g, 0.0) for g in have])
    for k in range(len(T_GRID) + 1):
        scar = z["base_scar"] if k == 0 else p >= T_GRID[k - 1]
        labels, count = ndimage.label(scar, structure=np.ones((3, 3, 3), dtype=bool))
        flat = labels.ravel()
        size = np.bincount(flat, minlength=count + 1)[1:].astype(float)
        safe = np.maximum(size, 1)
        level = {"size": size, "overlap": np.bincount(flat, gt.ravel().astype(float), count + 1)[1:],
                 "mean_p": np.bincount(flat, p.ravel(), count + 1)[1:] / safe,
                 "mean_u": np.bincount(flat, u.ravel(), count + 1)[1:] / safe}
        segs, labs, nrays = [], [], np.zeros(18)
        if a_ref:
            f_pred = vt.frames_of(myo | scar)
            lv_pred = vt.levels_of(f_pred, myo | scar)
            a_pred = vt.angles_for(f_pred, est)
            for s, lvl in lv_pred.items():
                frame = f_pred[s]
                if frame is None or s not in a_pred:
                    continue
                ant, inf = aha.name_points(*a_pred[s])
                seg = aha.ray_segments(ant, inf, lvl, len(frame.r_endo))
                np.add.at(nrays, seg, 1)
                sg, lb = _rays(frame, labels[s], seg)
                segs.append(sg)
                labs.append(lb)
        level["hit_seg"] = np.concatenate(segs) if segs else np.zeros(0, np.int16)
        level["hit_lab"] = np.concatenate(labs) if labs else np.zeros(0, np.int32)
        level["nrays"] = nrays
        entry["levels"].append(level)
    return entry


def command_cache(args) -> None:
    points = json.loads((vt.OUT / "points.json").read_text("utf-8"))
    est = {c: {int(k): v["points"] for k, v in p["seeds"]["2026"]["est"].items()} for c, p in points.items()}
    started = time.perf_counter()
    sets = [("ens3", OUT / "probs" / "ens3"), ("s2026", OUT / "probs" / "s2026")]
    sets += [(f"inner_{k}", OUT / "probs" / "inner" / f"fold_{k}") for k in range(5)]
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for name, folder in sets:
        target = OUT / "cache" / f"{name}.pkl"
        if target.exists():
            continue
        entries = [cache_entry(path, est[path.stem]) for path in sorted(folder.glob("*.npz"))]
        with open(target, "wb") as fh:
            pickle.dump(entries, fh)
        print(f"{name}: {len(entries)} patients, {time.perf_counter() - started:.0f} s", flush=True)


# --------------------------------------------------------------------------- evaluation
def load_set(name: str) -> list[dict]:
    with open(OUT / "cache" / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


def evaluate_mask(entries: list[dict], k: int, mi: int, pi: int, ui: int):
    """One mask configuration on a patient set -> (dice per patient, t_pred per segment (concatenated), keep counts)."""
    dice, t_pred = np.empty(len(entries)), []
    for n, e in enumerate(entries):
        lv = e["levels"][k]
        keep = ((lv["size"] * e["unit_ml"] >= MIN_ML[mi]) & (lv["mean_p"] >= P_CUT[pi]) & (lv["mean_u"] <= U_CUT[ui]))
        size, overlap = (lv["size"] * keep).sum(), (lv["overlap"] * keep).sum()
        total = size + e["gt_voxels"]
        dice[n] = 1.0 if total == 0 else 2 * overlap / total
        if not e["evaluable"]:
            continue
        kept = np.concatenate([[False], keep])[lv["hit_lab"]] if len(lv["hit_lab"]) else np.zeros(0, bool)
        num = np.bincount(lv["hit_seg"][kept], minlength=18) / aha.N_SAMPLES
        val = np.divide(num, lv["nrays"], out=np.zeros(18), where=lv["nrays"] > 0)
        t_pred.append(val[e["segments"]])
    return dice, np.concatenate(t_pred) if t_pred else np.zeros(0)


def set_arrays(entries: list[dict]) -> dict:
    ev = [e for e in entries if e["evaluable"]]
    t_ref = np.concatenate([e["t_ref"] for e in ev])
    normal = np.concatenate([np.full(len(e["segments"]), not e["pathological"]) for e in ev])
    pid = np.concatenate([np.full(len(e["segments"]), i) for i, e in enumerate(ev)])
    return {"t_ref": t_ref, "normal": normal, "pid": pid, "case_ids": [e["case_id"] for e in ev],
            "segments": np.concatenate([e["segments"] for e in ev])}


def kappa2(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n ** 2
    return (po - pe) / (1 - pe)


def objectives(dice: np.ndarray, t_pred: np.ndarray, arr: dict) -> np.ndarray:
    """(dice, false normal segments, sens50, spec50, kappa50) for every tau."""
    ref = arr["t_ref"] > 0.5
    fns = int((t_pred[arr["normal"]] >= 0.01).sum())
    out = []
    for tau in TAUS:
        pred = t_pred > tau
        tp, fn = (ref & pred).sum(), (ref & ~pred).sum()
        fp, tn = (~ref & pred).sum(), (~ref & ~pred).sum()
        out.append([dice.mean(), fns, tp / (tp + fn), tn / (tn + fp), kappa2(tp, fn, fp, tn)])
    return np.array(out)


def all_candidates(entries: list[dict]) -> pd.DataFrame:
    arr = set_arrays(entries)
    rows = []
    for k in range(GENES[0]):
        for mi in range(GENES[1]):
            for pi in range(GENES[2]):
                for ui in range(GENES[3]):
                    dice, t_pred = evaluate_mask(entries, k, mi, pi, ui)
                    for ti, o in enumerate(objectives(dice, t_pred, arr)):
                        rows.append((k, mi, pi, ui, ti, *o))
    return pd.DataFrame(rows, columns=["k", "mi", "pi", "ui", "ti", "dice", "fns", "sens", "spec", "kappa50"])


def select(cands: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Pre-registered lexicographic rule on the inner set (base = validation threshold, no filter, tau 0.5)."""
    base = cands[(cands.k == 0) & (cands.mi == 0) & (cands.pi == 0) & (cands.ui == 0) & (cands.ti == TAU_BASE)].iloc[0]
    c = cands[cands.dice >= base.dice - DICE_TOL]
    c = c[c.fns == c.fns.min()]
    s = c[c.spec >= base.spec - SPEC_TOL]
    c = s if len(s) else c
    c = c.sort_values(["kappa50", "dice"], ascending=False)
    return c.iloc[0], {"base": base.to_dict(), "spec_constraint_met": bool(len(s))}


def pareto(obj: np.ndarray) -> np.ndarray:
    """Non-dominated mask; ``obj`` columns to maximise."""
    keep = np.ones(len(obj), bool)
    for i in range(len(obj)):
        if not keep[i]:
            continue
        dom = (obj >= obj[i]).all(1) & (obj > obj[i]).any(1)
        if dom.any():
            keep[i] = False
    return keep


def obj_matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack([frame.dice, -frame.fns, frame.sens, frame.spec])


def nsga2(cands: pd.DataFrame, pop: int = 40, gens: int = 50, seed: int = SEED) -> dict:
    """NSGA-II (integer genes, uniform crossover, +-1 mutation, crowding distance) on the precomputed candidate table."""
    rng = np.random.default_rng(seed)
    table = cands.set_index(["k", "mi", "pi", "ui", "ti"])[["dice", "fns", "sens", "spec"]]
    seen: set = set()

    def fit(genes):
        seen.update(map(tuple, genes))
        return obj_matrix(table.loc[[tuple(g) for g in genes]].reset_index(drop=True))

    def fronts(obj):
        n = len(obj)
        dom = (obj[:, None, :] >= obj[None, :, :]).all(-1) & (obj[:, None, :] > obj[None, :, :]).any(-1)
        count = dom.sum(0)
        rank = np.full(n, -1)
        r, cur = 0, np.flatnonzero(count == 0)
        while len(cur):
            rank[cur] = r
            count = count - dom[cur].sum(0)
            count[rank >= 0] = -1
            cur = np.flatnonzero(count == 0)
            r += 1
        return rank

    def crowding(obj, idx):
        d = np.zeros(len(idx))
        for m in range(obj.shape[1]):
            o = obj[idx, m]
            order = np.argsort(o)
            d[order[[0, -1]]] = np.inf
            span = o[order[-1]] - o[order[0]]
            if span > 0:
                d[order[1:-1]] += (o[order[2:]] - o[order[:-2]]) / span
        return d

    genes = np.column_stack([rng.integers(0, g, pop) for g in GENES])
    obj = fit(genes)
    for _ in range(gens):
        rank = fronts(obj)
        crowd = np.zeros(len(genes))
        for r in np.unique(rank):
            idx = np.flatnonzero(rank == r)
            crowd[idx] = crowding(obj, idx)
        a, b = rng.integers(0, len(genes), (2, pop))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
        parents = np.where(better, a, b)
        mates = parents[rng.permutation(pop)]
        mask = rng.random((pop, len(GENES))) < 0.5
        child = np.where(mask, genes[parents], genes[mates])
        mut = rng.random((pop, len(GENES))) < 1.0 / len(GENES)
        child = np.clip(child + mut * rng.choice([-1, 1], child.shape), 0, np.array(GENES) - 1)
        allg = np.vstack([genes, child])
        allg = np.unique(allg, axis=0)
        allo = fit(allg)
        rank = fronts(allo)
        crowd = np.zeros(len(allg))
        for r in np.unique(rank):
            idx = np.flatnonzero(rank == r)
            crowd[idx] = crowding(allo, idx)
        order = np.lexsort((-crowd, rank))[:pop]
        genes, obj = allg[order], allo[order]
    final = fronts(obj) == 0
    return {"front": genes[final], "evaluations": len(seen)}


def segment_table(entries: list[dict], k: int, mi: int, pi: int, ui: int) -> tuple[pd.DataFrame, np.ndarray]:
    arr = set_arrays(entries)
    dice, t_pred = evaluate_mask(entries, k, mi, pi, ui)
    meta = {e["case_id"]: e for e in entries}
    frame = pd.DataFrame({"case_id": [arr["case_ids"][i] for i in arr["pid"]], "segment": arr["segments"],
                          "t_ref": arr["t_ref"], "t_pred": t_pred})
    frame["pathological"] = [meta[c]["pathological"] for c in frame.case_id]
    return frame, dice


def seg_metrics(frame: pd.DataFrame, tau) -> dict:
    """Pooled segment metrics; ``tau`` scalar or per row ("> 50 %" decision); kappa_w5 on the raw t (tau-free)."""
    ref, pred = (frame.t_ref > 0.5).to_numpy(), (frame.t_pred > tau).to_numpy()
    tp, fn, fp, tn = (ref & pred).sum(), (ref & ~pred).sum(), (~ref & pred).sum(), (~ref & ~pred).sum()
    c5 = np.zeros((5, 5))
    np.add.at(c5, (aha.category(frame.t_ref), aha.category(frame.t_pred)), 1)
    return {"kappa_50": kappa2(tp, fn, fp, tn), "sens_50": tp / (tp + fn), "spec_50": tn / (tn + fp),
            "kappa_w5": float(vt.kappa_from_confusion(c5)),
            "normals_false_segments": int((frame.t_pred[~frame.pathological] >= 0.01).sum())}


def paired_boot(a: pd.DataFrame, tau_a, b: pd.DataFrame, tau_b, dice_a, dice_b) -> dict:
    """b - a, bootstrap over patients (10 000, seed 2026); tau may be per-patient (Series by case_id)."""
    keys = ["case_id", "segment"]
    a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    assert (a[keys].to_numpy() == b[keys].to_numpy()).all()
    cases = sorted(a.case_id.unique())
    cidx = {c: i for i, c in enumerate(cases)}
    pid = a.case_id.map(cidx).to_numpy()

    def counts(frame, tau):
        t = tau if np.isscalar(tau) else frame.case_id.map(tau).to_numpy()
        ref, pred = frame.t_ref.to_numpy() > 0.5, frame.t_pred.to_numpy() > t
        out = np.zeros((len(cases), 4))
        for j, m in enumerate((ref & pred, ref & ~pred, ~ref & pred, ~ref & ~pred)):
            np.add.at(out[:, j], pid, m)
        return out

    ca, cb = counts(a, tau_a), counts(b, tau_b)
    da = pd.Series(dice_a).reindex(cases).to_numpy()
    db = pd.Series(dice_b).reindex(cases).to_numpy()

    def stats(c, w):
        tp, fn, fp, tn = (c * w[:, None]).sum(0)
        return np.array([kappa2(tp, fn, fp, tn), tp / (tp + fn), tn / (tn + fp)])

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cases), (B, len(cases)))
    point = stats(cb, np.ones(len(cases))) - stats(ca, np.ones(len(cases)))
    draws = []
    for row in idx:
        w = np.bincount(row, minlength=len(cases)).astype(float)
        draws.append(np.r_[stats(cb, w) - stats(ca, w), (w * (db - da)).sum() / w.sum()])
    draws = np.array(draws)
    point = np.r_[point, np.nanmean(db - da)]
    names = ("kappa_50", "sens_50", "spec_50", "dice_all")
    return {n: [round(float(point[i]), 4), round(float(np.nanpercentile(draws[:, i], 2.5)), 4),
                round(float(np.nanpercentile(draws[:, i], 97.5)), 4)] for i, n in enumerate(names)}


def main_system() -> tuple[pd.DataFrame, dict]:
    """10c main (ens3 + L2, tau 0.5): segments and patient Dice."""
    import scar_classifier as sc
    from cardiomri_gpu.scar_classifier import FEATURES, patient_dice
    from v4_scar_filter import outer_keep
    seg = pd.read_csv(vt.OUT / "segments.csv")
    seg = seg[seg.variant == "primary"][["case_id", "segment", "t_ref", "t_pred", "pathological"]]
    pts = pd.read_csv(vt.AUDIT / "patients.csv")
    comps = pd.read_csv(vt.AUDIT / "components_ens3.csv")
    sc.COLUMNS = list(FEATURES)
    keep, _ = outer_keep(comps, pts, "l2_A")
    dice = patient_dice(comps, pts, keep)
    assert abs(dice.mean() - 0.6975) < 5e-4
    return seg, dict(zip(pts.case_id, dice))


def command_search(args) -> None:
    started = time.perf_counter()
    outer = {name: load_set(name) for name in ("ens3", "s2026")}
    report = {"grid": {"t": ["val"] + list(T_GRID), "min_ml": MIN_ML, "p_cut": P_CUT,
                       "u_cut": [str(u) for u in U_CUT], "tau": TAUS}, "folds": {}}
    chosen, curves = {}, {s: {} for s in SENS_TARGETS}
    for fold in range(5):
        inner = load_set(f"inner_{fold}")
        cands = all_candidates(inner)
        cands.to_csv(OUT / f"candidates_fold_{fold}.csv", index=False)
        pick, info = select(cands)
        exact = cands[pareto(obj_matrix(cands))]
        ga = nsga2(cands)
        gtab = cands.set_index(["k", "mi", "pi", "ui", "ti"]).loc[[tuple(g) for g in ga["front"]]].reset_index()
        go = obj_matrix(gtab)
        eo = obj_matrix(exact)
        covered = np.array([((go >= e).all(1)).any() for e in eo])
        ga_pick, _ = select(pd.concat([gtab, cands[(cands.k == 0) & (cands.mi == 0) & (cands.pi == 0) &
                                                   (cands.ui == 0) & (cands.ti == TAU_BASE)]]))
        key = lambda r: tuple(int(r[c]) for c in ("k", "mi", "pi", "ui", "ti"))  # noqa: E731
        chosen[fold] = key(pick)
        report["folds"][str(fold)] = {
            "inner_patients": len(inner), "candidates": len(cands), "exact_front": int(len(exact)),
            "chosen": {"t": "val" if pick.k == 0 else T_GRID[int(pick.k) - 1], "min_ml": MIN_ML[int(pick.mi)],
                       "p_cut": P_CUT[int(pick.pi)], "u_cut": str(U_CUT[int(pick.ui)]), "tau": TAUS[int(pick.ti)]},
            "chosen_inner": {c: round(float(pick[c]), 4) for c in ("dice", "fns", "sens", "spec", "kappa50")},
            "base_inner": {c: round(float(info["base"][c]), 4) for c in ("dice", "fns", "sens", "spec", "kappa50")},
            "spec_constraint_met": info["spec_constraint_met"],
            "nsga2": {"evaluations": ga["evaluations"], "front": int(len(go)),
                      "exact_front_covered": round(float(covered.mean()), 3),
                      "same_choice": key(ga_pick) == key(pick)}}
        feas = cands[cands.dice >= info["base"]["dice"] - DICE_TOL]
        feas = feas[feas.fns == feas.fns.min()]
        for s in SENS_TARGETS:
            c = feas[feas.sens >= s]
            curves[s][fold] = key(c.sort_values(["spec", "dice"], ascending=False).iloc[0]) if len(c) else None
        print(f"fold {fold}: {len(cands)} candidates, {time.perf_counter() - started:.0f} s", flush=True)

    def outer_eval(name: str, choice: dict) -> tuple[pd.DataFrame, dict, pd.Series]:
        frames, dice, tau = [], {}, {}
        for fold in range(5):
            if choice[fold] is None:
                continue
            k, mi, pi, ui, ti = choice[fold]
            ents = [e for e in outer[name] if e["fold"] == fold]
            f, d = segment_table(ents, k, mi, pi, ui)
            frames.append(f)
            dice.update({e["case_id"]: v for e, v in zip(ents, d)})
            tau.update({c: TAUS[ti] for c in f.case_id.unique()})
        return pd.concat(frames), dice, pd.Series(tau)

    def summary(frame, tau, dice) -> dict:
        return {**{k: round(float(v), 4) for k, v in seg_metrics(frame, frame.case_id.map(tau)).items()},
                "dice_all": round(float(np.mean(list(dice.values()))), 4)}

    main_seg, main_dice = main_system()
    base_choice = {f: (0, 0, 0, 0, TAU_BASE) for f in range(5)}
    for name in ("ens3", "s2026"):
        sel_f, sel_d, sel_t = outer_eval(name, chosen)
        base_f, base_d, base_t = outer_eval(name, base_choice)
        if name == "ens3":                     # the cache reproduces 10c variant no_l2 (ens3, validation thresholds)
            ref = json.loads((vt.OUT / "report.json").read_text("utf-8"))["no_l2"]
            got = seg_metrics(base_f, 0.5)
            assert abs(got["kappa_50"] - ref["kappa_50"][0]) < 1e-3, (got, ref["kappa_50"])
            assert got["normals_false_segments"] == ref["normals_false_scar_segments"][0], got
        block = {"chosen": summary(sel_f, sel_t, sel_d), "no_l2_base": summary(base_f, base_t, base_d),
                 "chosen_minus_no_l2_base": paired_boot(base_f, 0.5, sel_f, sel_t, base_d, sel_d)}
        if name == "ens3":
            block["main_10c"] = {**{k: round(float(v), 4) for k, v in seg_metrics(main_seg, 0.5).items()},
                                 "dice_all": round(float(np.mean(list(main_dice.values()))), 4)}
            d = paired_boot(main_seg, 0.5, sel_f, sel_t, main_dice, sel_d)
            block["chosen_minus_main"] = d
            block["claim_improves_viability"] = bool(d["kappa_50"][1] > 0 and d["dice_all"][1] > -0.02 and
                                                     block["chosen"]["normals_false_segments"]
                                                     <= block["main_10c"]["normals_false_segments"])
            block["sens_curve"] = {}
            for s in SENS_TARGETS:
                if any(curves[s][f] is None for f in range(5)):
                    block["sens_curve"][str(s)] = "target not reachable on some inner set"
                    continue
                cf, cd, ct = outer_eval(name, curves[s])
                block["sens_curve"][str(s)] = summary(cf, ct, cd)
        report[name] = block
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("probs", "cache", "search"))
    args = parser.parse_args()
    {"probs": command_probs, "cache": command_cache, "search": command_search}[args.command](args)


if __name__ == "__main__":
    main()
