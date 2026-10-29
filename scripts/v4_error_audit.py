"""Error audit of the best system (ens3) on the EMIDEC + MyoPS out-of-fold patients -- diagnostic with ground truth.

Protocol: JOURNAL.md, "разбор ошибки ens3 — диагностика с GT; ПРОТОКОЛ до запуска".

``collect``  ens3 OOF masks (as stage 5f) and the oracle-myocardium run (GT myocardium fed to ScarSegNet); per patient
             error classes and oracle Dice; component tables for the refitted L2 filter
             -> ``outputs/v4/error_audit/{patients.csv, components_{ens3,oracle}.csv}``.
``junction`` split of the myocardium-junction losses and oracles (saved masks).
``thickness`` in-plane distance of the junction errors to the GT boundaries (ambiguity vs real error).
``report``   decomposition of 1 - Dice, oracles O1-O5, small scars -> ``report.json``.

    python -I scripts/v4_error_audit.py collect
    python -I scripts/v4_error_audit.py report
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
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, STRUCTURE, describe_case, patient_dice  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_ensemble_oof import ENSEMBLES, configure_aux, setup  # noqa: E402
from v4_scar_filter import load_fold, outer_keep  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "error_audit"
POOL = ("EMIDEC", "MyoPS")
FN_CLASSES = ("fn_missed_out", "fn_missed_in", "fn_partial_out", "fn_partial_in")
FP_CLASSES = ("fp_false_comp", "fp_excess")


def boundary_band(gt: np.ndarray) -> np.ndarray:
    """Voxels at most 1 px in-plane from the GT scar boundary (both sides), slice by slice ((H, W, S) arrays)."""
    band = np.zeros_like(gt, bool)
    cross = ndimage.generate_binary_structure(2, 1)
    for s in range(gt.shape[2]):
        g = gt[..., s]
        if g.any():
            band[..., s] = ndimage.binary_dilation(g, cross) & ~ndimage.binary_erosion(g, cross, border_value=0)
    return band


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    total = int(pred.sum()) + int(gt.sum())
    return 1.0 if total == 0 else 2.0 * int((pred & gt).sum()) / total


def error_classes(pred: np.ndarray, gt: np.ndarray, myo: np.ndarray) -> dict:
    """Voxel counts of every error class and the oracle Dice values O2-O5 for one patient."""
    tp = int((pred & gt).sum())
    gt_lab, n_gt = ndimage.label(gt, structure=STRUCTURE)
    pr_lab, n_pr = ndimage.label(pred, structure=STRUCTURE)
    missed_gt = np.zeros_like(gt)
    for i in range(1, n_gt + 1):
        comp = gt_lab == i
        if not (comp & pred).any():
            missed_gt |= comp
    false_pr = np.zeros_like(pred)
    for i in range(1, n_pr + 1):
        comp = pr_lab == i
        if not (comp & gt).any():
            false_pr |= comp
    fn = gt & ~pred
    fp = pred & ~gt
    out = {"tp": tp,
           "fn_missed_out": int((fn & missed_gt & ~myo).sum()), "fn_missed_in": int((fn & missed_gt & myo).sum()),
           "fn_partial_out": int((fn & ~missed_gt & ~myo).sum()), "fn_partial_in": int((fn & ~missed_gt & myo).sum()),
           "fp_false_comp": int((fp & false_pr).sum()), "fp_excess": int((fp & ~false_pr).sum())}
    band = boundary_band(gt)
    out["err_boundary"] = int(((fn | fp) & band).sum())
    out["O2"] = dice(pred | (gt & ~myo), gt)
    out["O3"] = dice(pred & ~false_pr, gt)
    out["O4"] = dice((pred & ~band) | (gt & band), gt)
    out["O5"] = dice(pred | missed_gt, gt)
    out["gt_components"] = int(n_gt)
    out["gt_components_missed"] = int(sum(1 for i in range(1, n_gt + 1) if not ((gt_lab == i) & pred).any()))
    return out


def command_collect(args) -> None:
    config, geometry, device = setup(args.device)
    configure_aux(args.ensemble)                       # stage 11a (no-op for single-channel ensembles)
    members = ENSEMBLES[args.ensemble]
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    OUT.mkdir(parents=True, exist_ok=True)
    rows, comps = [], {"ens3": [], "oracle": []}
    started = time.perf_counter()
    for fold in range(5):
        split = json.loads((V4 / members[0] / f"fold_{fold}" / "split.json").read_text("utf-8"))
        cascades = []
        for run in members:
            nets = load_fold(V4 / run, fold, config, device)
            cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
        thresholds = [json.loads((V4 / run / f"fold_{fold}" / "thresholds.json").read_text("utf-8")) for run in members]
        mean = {k: float(np.mean([t[k] for t in thresholds])) for k in ("myo", "scar")}
        crop = {"crop": detector(fold, config, device)}
        for case_id in split["heldout"]:
            record = index[case_id]
            if record.dataset not in POOL:
                continue
            with torch.no_grad():
                patient, comp_rows, masks = describe_case(record, crop, mean, geometry, device, cascades=cascades,
                                                          return_masks=True)
                _, o_rows, o_masks = describe_case(record, crop, mean, geometry, device, cascades=cascades,
                                                   oracle_myocardium=True, return_masks=True)
            pred = masks["labels"] > 0
            gt = masks["gt_scar"]
            row = {**patient, "fold": fold, "dice_scar": dice(pred, gt),
                   "dice_oracle_myo": dice(o_masks["labels"] > 0, gt),
                   "pred_myo_covers_gt_scar": float((gt & masks["myocardium"]).sum() / max(1, gt.sum())),
                   "gt_myo_voxels": int(masks["gt_myocardium"].sum()),
                   **error_classes(pred, gt, masks["myocardium"])}
            if args.save_masks:
                np.savez_compressed(OUT / "masks" / f"{case_id}.npz", labels=masks["labels"].astype(np.int16),
                                    oracle_labels=o_masks["labels"].astype(np.int16), myo=masks["myocardium"],
                                    gt=gt, gt_myo=masks["gt_myocardium"])
            rows.append(row)
            comps["ens3"].extend({**r, "fold": fold} for r in comp_rows)
            comps["oracle"].extend({**r, "fold": fold} for r in o_rows)
        del cascades
        torch.cuda.empty_cache()
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "patients.csv", index=False)
    for name, c in comps.items():
        pd.DataFrame(c).to_csv(OUT / f"components_{name}.csv", index=False)


def l2_dice(comps: pd.DataFrame, patients: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Patient Dice after the outer leave-fold-out L2 (A) and the keep mask of every component."""
    sc.COLUMNS = list(FEATURES)
    keep, _ = outer_keep(comps, patients, "l2_A")
    return patient_dice(comps, patients, keep), keep


def command_report(args) -> None:
    pts = pd.read_csv(OUT / "patients.csv")
    comps = pd.read_csv(OUT / "components_ens3.csv")
    o_comps = pd.read_csv(OUT / "components_oracle.csv")
    raw = patient_dice(comps, pts, np.ones(len(comps), bool))
    assert np.abs(raw - pts.dice_scar.to_numpy()).max() < 1e-6
    pts["dice_l2"], keep = l2_dice(comps, pts)
    pts["dice_oracle_l2"], _ = l2_dice(o_comps, pts)
    path = pts.has_true_scar.to_numpy()
    p = pts[path].copy()

    def decomposition(frame: pd.DataFrame) -> dict:
        denom = (2 * frame.tp + frame[list(FN_CLASSES + FP_CLASSES)].sum(axis=1)).clip(lower=1)
        out = {k: round(float((frame[k] / denom).mean()), 4) for k in FN_CLASSES + FP_CLASSES}
        out["boundary_1px"] = round(float((frame.err_boundary / denom).mean()), 4)
        out["one_minus_dice"] = round(float(1 - frame.dice_scar.mean()), 4)
        out["sum_of_classes"] = round(sum(out[k] for k in FN_CLASSES + FP_CLASSES), 4)
        return out

    # L2-filtered masks: removed components become FN (true parts) / remove FP; recompute from component table
    removed = comps[~keep]
    rem = removed.groupby("case_id").agg(rem_size=("size_voxels", "sum"), rem_overlap=("overlap_voxels", "sum"))
    rem_false = removed[removed.overlap_voxels == 0].groupby("case_id")["size_voxels"].sum().rename("rem_false")
    pf = p.set_index("case_id").join(rem).join(rem_false).fillna(0)
    lost_tp = pf.rem_overlap
    l2_tp = pf.tp - lost_tp
    l2_fp_false = pf.fp_false_comp - pf.rem_false
    l2_fp_excess = pf.fp_excess - (pf.rem_size - pf.rem_overlap - pf.rem_false)
    l2_denom = (2 * l2_tp + (pf[list(FN_CLASSES)].sum(axis=1) + lost_tp) + l2_fp_false + l2_fp_excess).clip(lower=1)
    l2_dec = {"fn_existing": round(float((pf[list(FN_CLASSES)].sum(axis=1) / l2_denom).mean()), 4),
              "fn_removed_by_filter": round(float((lost_tp / l2_denom).mean()), 4),
              "fp_false_comp": round(float((l2_fp_false / l2_denom).mean()), 4),
              "fp_excess": round(float((l2_fp_excess / l2_denom).mean()), 4),
              "one_minus_dice_l2": round(float(1 - p.dice_l2.mean()), 4)}

    base_path, base_all = float(p.dice_scar.mean()), float(pts.dice_l2.mean())
    oracles = {
        "O1_oracle_myocardium": {"path": round(float(p.dice_oracle_myo.mean()) - base_path, 4),
                                 "all_l2": round(float(pts.dice_oracle_l2.mean()) - base_all, 4)},
    }
    for k in ("O2", "O3", "O4", "O5"):
        oracles[k] = {"path": round(float(p[k].mean()) - base_path, 4)}
    tert = pd.qcut(p.gt_voxels * p.unit_mm3, 3, labels=["small", "mid", "large"])
    small = {str(t): {"n": int((tert == t).sum()), "dice": round(float(p.dice_scar[tert == t].mean()), 4),
                      "dice_l2": round(float(p.dice_l2[tert == t].mean()), 4),
                      "volume_ml_median": round(float((p.gt_voxels * p.unit_mm3)[tert == t].median() / 1000), 2)}
             for t in ("small", "mid", "large")}
    report = {
        "patients": int(len(pts)), "pathological": int(path.sum()),
        "check": {"dice_path_raw": round(base_path, 4), "dice_all_l2": round(base_all, 4),
                  "reference_5f": {"dice_path_raw": 0.603, "dice_all_l2": 0.698}},
        "decomposition_raw": decomposition(p),
        "decomposition_l2": l2_dec,
        "gt_scar_covered_by_pred_myocardium": round(float(p.pred_myo_covers_gt_scar.mean()), 4),
        "gt_components": int(p.gt_components.sum()), "gt_components_missed": int(p.gt_components_missed.sum()),
        "patients_lost_l2": int((p.dice_l2 < 1e-6).sum()),
        "oracles_delta": oracles,
        "by_gt_volume_tertile": small,
        "per_dataset": {ds: {"n": int((p.dataset == ds).sum()),
                             "dice_path_raw": round(float(p.dice_scar[p.dataset == ds].mean()), 4),
                             "O1": round(float(p.dice_oracle_myo[p.dataset == ds].mean()
                                               - p.dice_scar[p.dataset == ds].mean()), 4),
                             "O2": round(float(p.O2[p.dataset == ds].mean() - p.dice_scar[p.dataset == ds].mean()), 4),
                             "decomposition": decomposition(p[p.dataset == ds])}
                        for ds in POOL},
    }
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def command_junction(args) -> None:
    """Split of the myocardium-junction losses (from the saved masks; pathological patients)."""
    pts = pd.read_csv(OUT / "patients.csv")
    rows = []
    for r in pts[pts.has_true_scar].itertuples():
        m = np.load(OUT / "masks" / f"{r.case_id}.npz")
        pred, gt, myo, gmyo = m["labels"] > 0, m["gt"], m["myo"], m["gt_myo"]
        orc = m["oracle_labels"] > 0
        tp = int((pred & gt).sum())
        fp, fn = pred & ~gt, gt & ~pred
        denom = max(1, 2 * tp + int(fp.sum()) + int(fn.sum()))
        rows.append({
            "case_id": r.case_id, "dataset": r.dataset, "dice": dice(pred, gt), "dice_oracle": dice(orc, gt),
            # where the false scar voxels are
            "fp_in_gt_myo": int((fp & gmyo).sum()) / denom, "fp_out_gt_myo": int((fp & ~gmyo).sum()) / denom,
            "fp_out_pred_myo": int((fp & ~myo).sum()) / denom,
            "fn_out_pred_myo": int((fn & ~myo).sum()) / denom, "fn_in_pred_myo": int((fn & myo).sum()) / denom,
            # oracle splits: confine to GT myocardium (FP part) / add GT scar outside predicted myocardium (FN part)
            "O6_confine_gt_myo": dice(pred & gmyo, gt), "O2_add_out": dice(pred | (gt & ~myo), gt),
            "O7_both": dice((pred & gmyo) | (gt & ~myo), gt),
            # no-oracle check: confine to the predicted myocardium
            "N1_confine_pred_myo": dice(pred & myo, gt),
            # predicted myocardium vs GT myocardium in and around the scar
            "myo_dice": dice(myo, gmyo),
            "gt_scar_in_pred_myo": float((gt & myo).sum() / max(1, gt.sum())),
            "gt_healthy_myo_in_pred_myo": float((gmyo & ~gt & myo).sum() / max(1, (gmyo & ~gt).sum())),
            # oracle run
            "oracle_fp_excess_share": int((orc & ~gt).sum()) / max(1, 2 * int((orc & gt).sum()) + int((orc ^ gt).sum())),
        })
    f = pd.DataFrame(rows)
    base = f.dice.mean()
    out = {"n": int(len(f)), "dice": round(float(base), 4),
           "loss_share": {k: round(float(f[k].mean()), 4) for k in
                          ("fp_in_gt_myo", "fp_out_gt_myo", "fp_out_pred_myo", "fn_out_pred_myo", "fn_in_pred_myo")},
           "delta": {k: round(float(f[k].mean() - base), 4) for k in
                     ("dice_oracle", "O6_confine_gt_myo", "O2_add_out", "O7_both", "N1_confine_pred_myo")},
           "myocardium": {k: round(float(f[k].mean()), 4) for k in
                          ("myo_dice", "gt_scar_in_pred_myo", "gt_healthy_myo_in_pred_myo")},
           "oracle_fp_share": round(float(f.oracle_fp_excess_share.mean()), 4)}
    f.to_csv(OUT / "junction_patients.csv", index=False)
    atomic_write_json(out, OUT / "junction.json")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def command_thickness(args) -> None:
    """In-plane distance (px) of the junction errors to the GT myocardium boundary: 1-2 px = contour ambiguity."""
    pts = pd.read_csv(OUT / "patients.csv")
    acc = {"fp_out_gt_myo": [], "fn_out_pred_myo": [], "fp_in_gt_myo": [], "fn_in_pred_myo": []}
    per = []
    for r in pts[pts.has_true_scar].itertuples():
        m = np.load(OUT / "masks" / f"{r.case_id}.npz")
        pred, gt, myo, gmyo = m["labels"] > 0, m["gt"], m["myo"], m["gt_myo"]
        d_out = np.zeros(gt.shape)      # distance outside the GT myocardium to it
        d_in_gt = np.zeros(gt.shape)    # distance inside the GT scar to its boundary
        d_out_gt = np.zeros(gt.shape)   # distance outside the GT scar to it
        for s in range(gt.shape[2]):
            if gmyo[..., s].any():
                d_out[..., s] = ndimage.distance_transform_edt(~gmyo[..., s])
            if gt[..., s].any():
                d_in_gt[..., s] = ndimage.distance_transform_edt(gt[..., s])
                d_out_gt[..., s] = ndimage.distance_transform_edt(~gt[..., s])
            else:
                d_out_gt[..., s] = 99
        fp, fn = pred & ~gt, gt & ~pred
        groups = {"fp_out_gt_myo": d_out[fp & ~gmyo], "fn_out_pred_myo": d_in_gt[fn & ~myo],
                  "fp_in_gt_myo": d_out_gt[fp & gmyo], "fn_in_pred_myo": d_in_gt[fn & myo]}
        for k, v in groups.items():
            acc[k].append(v)
    out = {}
    for k, vs in acc.items():
        v = np.concatenate(vs)
        out[k] = {"voxels": int(v.size), "le_1px": round(float((v <= 1.0).mean()), 3),
                  "le_2px": round(float((v <= 2.0).mean()), 3), "le_3px": round(float((v <= 3.0).mean()), 3),
                  "median_px": round(float(np.median(v)), 2)}
    atomic_write_json(out, OUT / "thickness.json")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--device", default="cuda")
    c.add_argument("--save-masks", action="store_true")
    sub.add_parser("report")
    sub.add_parser("junction")
    sub.add_parser("thickness")
    for sp in sub.choices.values():
        sp.add_argument("--ensemble", default="ens3", choices=tuple(ENSEMBLES),
                        help="ens3 -> outputs/v4/error_audit; other ensembles -> outputs/v4/error_audit/<name>")
    args = parser.parse_args()
    global OUT
    if args.ensemble != "ens3":
        OUT = OUT / args.ensemble
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "collect" and args.save_masks:
        (OUT / "masks").mkdir(parents=True, exist_ok=True)
    {"collect": command_collect, "report": command_report, "junction": command_junction, "thickness": command_thickness}[args.command](args)


if __name__ == "__main__":
    main()
