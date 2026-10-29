"""Stage 11g-0: grey zone -- where the ens3 "excess" lies in intensity and how the expert includes intermediate enhancement.

Pre-registration: JOURNAL.md, "11g-0 — серая зона ...; ПРЕДРЕГИСТРАЦИЯ".

79 pathological OOF patients, image geometry, ens3 masks without the filter (``error_audit/masks``), raw LGE.
z = (I - mu) / (1.4826 MAD) against the remote myocardium (GT myocardium > 10 mm from GT scar and outside predicted scar;
per slice with >= 30 px, else per patient).  Bins z < 2, 2-3, 3-5, >= 5; FWHM: I >= 0.5 * p98(I in GT scar).
Output: ``outputs/v4/grey_zone/{patients.csv, report.json}``.

    python -I scripts/v4_grey_zone.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import load_case, manifest_records  # noqa: E402
from v4_cv import MANIFEST  # noqa: E402
from v4_label_consistency import spearman_ci  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "grey_zone"
REMOTE_MM, MIN_REMOTE, MIN_GREY = 10.0, 30, 20
BINS = (("lt2", -np.inf, 2), ("2to3", 2, 3), ("3to5", 3, 5), ("ge5", 5, np.inf))
B, SEED = 10_000, 2026


def robust(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    return med, max(1.4826 * float(np.median(np.abs(values - med))), 1e-6)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def match_inclusion(pred: np.ndarray, grey: np.ndarray, z: np.ndarray, target: float) -> np.ndarray:
    """O7: in the grey set, keep the predicted share equal to ``target`` -- drop lowest-z or add highest-z grey pixels."""
    out = pred.copy()
    idx = np.flatnonzero(grey.ravel())
    want = int(round(target * len(idx)))
    have = int(pred.ravel()[idx].sum())
    zf, flat = z.ravel(), out.ravel()
    if have > want:
        inside = idx[flat[idx]]
        flat[inside[np.argsort(zf[inside])][: have - want]] = False
    elif have < want:
        outside = idx[~flat[idx]]
        flat[outside[np.argsort(-zf[outside])][: want - have]] = True
    return flat.reshape(pred.shape)


def main() -> None:
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    audit = pd.read_csv(V4 / "error_audit/patients.csv").set_index("case_id")
    offsets = pd.read_csv(V4 / "label_offset/patients.csv").set_index("case_id")
    rows, pooled = [], {name: 0 for name, *_ in BINS}
    for case_id in audit.index[audit.has_true_scar]:
        record = index[case_id]
        image, _, spacing = load_case(record, "cpu")
        img = image.permute(1, 2, 0).numpy().astype(np.float64)
        sp = (float(spacing[0]), float(spacing[1]))
        m = np.load(V4 / "error_audit/masks" / f"{case_id}.npz")
        pred, gt, gt_myo, myo = m["labels"] > 0, m["gt"], m["gt_myo"], m["myo"]
        z = np.zeros_like(img)
        dist = np.full(img.shape, np.inf)
        all_remote = []
        for k in range(img.shape[2]):
            if gt[..., k].any():
                dist[..., k] = ndimage.distance_transform_edt(~gt[..., k], sampling=sp)
            remote = gt_myo[..., k] & (dist[..., k] > REMOTE_MM) & ~pred[..., k]
            all_remote.append(img[..., k][remote])
        pool = np.concatenate(all_remote)
        mu_p, sd_p = robust(pool) if len(pool) >= MIN_REMOTE else robust(img[gt_myo & ~gt])
        for k in range(img.shape[2]):
            mu, sd = robust(all_remote[k]) if len(all_remote[k]) >= MIN_REMOTE else (mu_p, sd_p)
            z[..., k] = (img[..., k] - mu) / sd
        band = np.stack([ndimage.binary_dilation(gt_myo[..., k]) for k in range(img.shape[2])], axis=2)
        excess = pred & ~gt & band
        row = {"case_id": case_id, "dataset": record.dataset, "excess_vox": int(excess.sum()),
               "P": float(offsets.P.get(case_id, np.nan))}
        for name, lo, hi in BINS:
            sel = excess & (z >= lo) & (z < hi)
            row[f"excess_{name}"] = float(sel.sum()) / max(int(excess.sum()), 1)
            pooled[name] += int(sel.sum())
        fwhm = 0.5 * np.percentile(img[gt], 98)
        row["excess_fwhm"] = float((excess & (img >= fwhm)).sum()) / max(int(excess.sum()), 1)
        near = gt_myo & (dist <= REMOTE_MM)
        grey = near & (z >= 2) & (z < 5)
        for name, sel in (("grey", grey), ("core", near & (z >= 5)), ("plain", near & (z < 2))):
            ok = sel.sum() >= MIN_GREY
            row[f"expert_incl_{name}"] = float(gt[sel].mean()) if ok else np.nan
            row[f"model_incl_{name}"] = float(pred[sel].mean()) if ok else np.nan
        base = dice(pred, gt)
        row["dice_base"] = base
        row["dice_drop_lt2"] = dice(pred & (z >= 2), gt)
        row["dice_O7"] = (dice(match_inclusion(pred, grey, z, row["expert_incl_grey"]), gt)
                          if not np.isnan(row["expert_incl_grey"]) else base)
        fp = audit.loc[case_id, ["fp_false_comp", "fp_excess"]].sum()
        fn = audit.loc[case_id, ["fn_missed_out", "fn_missed_in", "fn_partial_out", "fn_partial_in"]].sum()
        row["excess_share"] = audit.loc[case_id, "fp_excess"] / max(2 * audit.loc[case_id, "tp"] + fp + fn, 1)
        rows.append(row)
        print(f"{case_id}: excess {row['excess_vox']}, z<2 {row['excess_lt2']:.2f}, grey incl expert "
              f"{row['expert_incl_grey']:.2f} model {row['model_incl_grey']:.2f}", flush=True)
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)

    def ci(values) -> list[float]:
        v = np.asarray(values, float)
        v = v[~np.isnan(v)]
        boots = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
        return [round(float(v.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                round(float(np.percentile(boots, 97.5)), 4)]

    total = sum(pooled.values())
    report = {"n": int(len(frame)),
              "excess_composition_pooled": {k: round(v / max(total, 1), 4) for k, v in pooled.items()},
              "excess_composition_patient_mean": {name: ci(frame[f"excess_{name}"]) for name, *_ in BINS},
              "excess_fwhm_patient_mean": ci(frame.excess_fwhm)}
    for name in ("grey", "core", "plain"):
        report[f"inclusion_{name}"] = {
            "expert": ci(frame[f"expert_incl_{name}"]), "model": ci(frame[f"model_incl_{name}"]),
            "by_dataset": {d: {"expert": round(float(g[f"expert_incl_{name}"].mean()), 3),
                               "model": round(float(g[f"model_incl_{name}"].mean()), 3), "n": int(len(g))}
                           for d, g in frame.groupby("dataset")}}
    ok = frame.dropna(subset=["expert_incl_grey", "P"])
    report["spearman_expert_grey_vs_P"] = spearman_ci(ok.expert_incl_grey.to_numpy(), ok.P.to_numpy())
    gap = (frame.model_incl_grey - frame.expert_incl_grey).to_numpy()
    sel = ~np.isnan(gap)
    report["spearman_model_minus_expert_grey_vs_excess"] = spearman_ci(gap[sel], frame.excess_share.to_numpy()[sel])
    report["oracle_drop_lt2"] = ci(frame.dice_drop_lt2 - frame.dice_base)
    report["oracle_O7"] = ci(frame.dice_O7 - frame.dice_base)
    report["dice_base"] = round(float(frame.dice_base.mean()), 4)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
