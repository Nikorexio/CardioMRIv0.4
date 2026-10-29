"""O6 oracle: shift the ens3 scar contour by the patient's measured expert-contour offset (11d-0b) -- the share of the
error owed to between-patient inconsistency of the expert contour.  Diagnostic with ground truth (P comes from the GT).

Pre-registration: JOURNAL.md, "O6-оракул ...; ПРЕДРЕГИСТРАЦИЯ".

delta_mm = -g * P * 0.729 (P > 0: the expert draws narrower than image-alike regions of other patients -> shrink);
g = 2.0 (inverse recovery slope of synthetic shifts, label_offset/validate.json).  Per slice, image geometry:
new = {SDF_pred <= -delta} (EDT in mm); growth only inside the predicted myocardium or the former scar.
Variants: O6 (patient P, g = 2), O6_g1 (g = 1), O6_ds (dataset mean P), control (P of other patients of the same dataset,
100 permutations).  Output: ``outputs/v4/oracle_o6/{patients.csv, report.json}``.

    python -I scripts/v4_oracle_o6.py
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
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.nifti import read_nifti  # noqa: E402
from v4_cv import MANIFEST  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "oracle_o6"
PITCH, GAIN = 0.729, 2.0
B, SEED, PERM = 10_000, 2026, 100


def shifted(pred: np.ndarray, myo: np.ndarray, spacing, delta_mm: float) -> np.ndarray:
    """Occupancy (H, W, S) in [0, 1] of ``pred`` with its contour moved by ``delta_mm`` (> 0 grows), slice by slice.

    Sub-pixel: half-pixel signed distance (contour between pixel centres) and a linear partial-volume occupancy
    ``clip(0.5 - (sdf - delta) / s, 0, 1)`` with ``s`` the mean in-plane pixel size -- at ``delta = 0`` it is exactly the
    binary mask.  (The first version thresholded the SDF and could not move a contour by less than a pixel: EMIDEC pixels
    are 1.4-1.9 mm, most shifts are smaller.)  Growth only inside the predicted myocardium or the former scar.
    """
    s = 0.5 * (spacing[0] + spacing[1])
    out = pred.astype(np.float64)
    if abs(delta_mm) < 1e-9:
        return out
    allowed = (myo | pred).astype(np.float64)
    for z in range(pred.shape[2]):
        p = pred[..., z]
        if not p.any():
            continue
        sdf = np.where(p, -(ndimage.distance_transform_edt(p, sampling=spacing) - s / 2),
                       ndimage.distance_transform_edt(~p, sampling=spacing) - s / 2)
        occ = np.clip(0.5 - (sdf - delta_mm) / s, 0.0, 1.0)
        out[..., z] = occ * allowed[..., z] if delta_mm > 0 else occ
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of an occupancy (or binary) map ``a`` against the binary GT ``b``."""
    a = a.astype(np.float64)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a * b).sum() / s)


def main() -> None:
    offsets = pd.read_csv(V4 / "label_offset/patients.csv").set_index("case_id")
    path = offsets[offsets.pathological & offsets.P.notna()]
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    ds_mean = path.groupby("dataset").P.mean().to_dict()
    rng = np.random.default_rng(SEED)
    perms = {d: [rng.permutation(g.index.to_numpy()) for _ in range(PERM)] for d, g in path.groupby("dataset")}
    pos = {d: {c: i for i, c in enumerate(g.index)} for d, g in path.groupby("dataset")}
    rows = []
    for case_id, row in path.iterrows():
        z = np.load(V4 / "error_audit/masks" / f"{case_id}.npz")
        pred, myo, gt = z["labels"] > 0, z["myo"], z["gt"]
        _, spacing = read_nifti(index[case_id].image)
        sp = (float(spacing[0]), float(spacing[1]))
        d = row.dataset
        res = {"case_id": case_id, "dataset": d, "P": row.P, "base": dice(pred, gt)}
        res["O6"] = dice(shifted(pred, myo, sp, -GAIN * row.P * PITCH), gt)
        res["O6_g1"] = dice(shifted(pred, myo, sp, -row.P * PITCH), gt)
        res["O6_ds"] = dice(shifted(pred, myo, sp, -GAIN * ds_mean[d] * PITCH), gt)
        ctrl = []
        for perm in perms[d][:PERM]:
            other = perm[pos[d][case_id]]
            ctrl.append(dice(shifted(pred, myo, sp, -GAIN * path.loc[other, "P"] * PITCH), gt))
        res["control"] = float(np.mean(ctrl))
        fp, fn = (pred & ~gt).sum(), (gt & ~pred).sum()
        res["excess_vox"], res["miss_vox"] = int(fp), int(fn)
        rows.append(res)
        print(f"{case_id}: base {res['base']:.3f} O6 {res['O6']:.3f} ds {res['O6_ds']:.3f} ctrl {res['control']:.3f}",
              flush=True)
    frame = pd.DataFrame(rows)
    report = {"n": int(len(frame)), "gain": GAIN, "dataset_mean_P": {k: round(v, 3) for k, v in ds_mean.items()}}
    for cohort, sel in (("all", frame), ("EMIDEC", frame[frame.dataset == "EMIDEC"]),
                        ("MyoPS", frame[frame.dataset == "MyoPS"])):
        block = {"base": round(float(sel.base.mean()), 4)}
        for v in ("O6", "O6_g1", "O6_ds", "control"):
            diff = (sel[v] - sel.base).to_numpy()
            boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
            block[v] = {"dice": round(float(sel[v].mean()), 4),
                        "delta": [round(float(diff.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                                  round(float(np.percentile(boots, 97.5)), 4)]}
        block["share_of_error_O6"] = round(float((sel.O6 - sel.base).mean() / (1 - sel.base.mean())), 3)
        report[cohort] = block
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
