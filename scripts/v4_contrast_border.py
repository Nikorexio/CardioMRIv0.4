"""Stage 11a-0: is the endocardial border in the scar zone visible on C0 (bSSFP) / T2 where LGE fails? (MyoPS 25, CPU).

Pre-registration: JOURNAL.md, "этап 11a — второй контраст для эндокарда; 11a-0 проверка механизма".

Per slice (ground truth, MyoPS labels: 200 myocardium, 1220 edema, 2221 scar, 500 LV blood): the endocardial border is
the myocardium pixels 4-adjacent to LV blood.  Bands of 2 px on both sides of the border (myocardium side / blood side) are
split by zone: "scar" -- the border pixel lies within 2 px of GT scar; "healthy" -- farther than 4 px from scar and edema.
Separability of the border per modality and zone: d' = |mean(blood band) - mean(myo band)| / pooled SD, on the raw
intensities of DE (LGE), C0 and T2 (the three series share geometry).  Output: ``outputs/v4/contrast_border/``.

    python -I scripts/v4_contrast_border.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardiomri_gpu import paths  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402

DATA = paths.get("data_root") / "MyoPS 2020 Dataset"
OUT = ROOT / "outputs/v4/contrast_border"
MODALITIES = ("DE", "C0", "T2")
B, SEED = 10_000, 2026


def bands(myo: np.ndarray, blood: np.ndarray, scar: np.ndarray, edema: np.ndarray) -> dict:
    cross = ndimage.generate_binary_structure(2, 1)
    border = myo & ndimage.binary_dilation(blood, cross)
    if not border.any():
        return {}
    d_border = ndimage.distance_transform_edt(~border)
    d_scar = ndimage.distance_transform_edt(~scar) if scar.any() else np.full(myo.shape, np.inf)
    d_lesion = ndimage.distance_transform_edt(~(scar | edema)) if (scar | edema).any() else np.full(myo.shape, np.inf)
    # nearest border pixel of every band pixel decides its zone
    _, (iy, ix) = ndimage.distance_transform_edt(~border, return_indices=True)
    near_scar = d_scar[iy, ix] <= 2
    healthy = d_lesion[iy, ix] > 4
    myo_band, blood_band = myo & (d_border <= 2), blood & (d_border <= 2)
    return {"scar": (myo_band & near_scar, blood_band & near_scar),
            "healthy": (myo_band & healthy, blood_band & healthy)}


def dprime(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float(abs(b.mean() - a.mean()) / max(pooled, 1e-6))


def main() -> None:
    rows = []
    for gd in sorted((DATA / "train25_myops_gd").glob("myops_training_*_gd.nii.gz")):
        case = gd.name.split("_")[2]
        label = np.asarray(nib.load(gd).dataobj)
        images = {m: np.asarray(nib.load(DATA / "train25" / f"myops_training_{case}_{m}.nii.gz").dataobj, float)
                  for m in MODALITIES}
        for z in range(label.shape[2]):
            lab = label[..., z]
            myo = np.isin(lab, (200, 1220, 2221))
            blood, scar, edema = lab == 500, lab == 2221, lab == 1220
            zones = bands(myo, blood, scar, edema)
            for zone, (m_band, b_band) in zones.items():
                if m_band.sum() < 5 or b_band.sum() < 5:
                    continue
                row = {"case_id": f"MyoPS_{case}", "slice": z, "zone": zone,
                       "n_myo": int(m_band.sum()), "n_blood": int(b_band.sum())}
                for m in MODALITIES:
                    img = images[m][..., z]
                    row[f"d_{m}"] = dprime(img[m_band], img[b_band])
                    row[f"sign_{m}"] = float(np.sign(img[b_band].mean() - img[m_band].mean()))
                rows.append(row)
    frame = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "slices.csv", index=False)
    # patient level: mean over slices, then bootstrap over patients
    pat = frame.groupby(["case_id", "zone"])[[f"d_{m}" for m in MODALITIES]].mean().reset_index()
    rng = np.random.default_rng(SEED)
    report = {"n_slices": {z: int((frame.zone == z).sum()) for z in ("scar", "healthy")}}
    for zone in ("scar", "healthy"):
        p = pat[pat.zone == zone].set_index("case_id")
        report[zone] = {"n_patients": int(len(p))}
        for m in MODALITIES:
            v = p[f"d_{m}"].dropna().to_numpy()
            boots = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
            report[zone][f"d_{m}"] = [round(float(v.mean()), 3), round(float(np.percentile(boots, 2.5)), 3),
                                      round(float(np.percentile(boots, 97.5)), 3)]
    both = pat.pivot(index="case_id", columns="zone").dropna()
    for m in MODALITIES:
        diff = (both[(f"d_{m}", "scar")] - both[(f"d_{m}", "healthy")]).to_numpy()
        boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
        report[f"scar_minus_healthy_d_{m}"] = [round(float(diff.mean()), 3), round(float(np.percentile(boots, 2.5)), 3),
                                               round(float(np.percentile(boots, 97.5)), 3)]
    sc = pat[pat.zone == "scar"].set_index("case_id").dropna()
    for m in ("C0", "T2"):
        diff = (sc[f"d_{m}"] - sc["d_DE"]).to_numpy()
        boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
        report[f"scar_zone_{m}_minus_DE"] = [round(float(diff.mean()), 3), round(float(np.percentile(boots, 2.5)), 3),
                                             round(float(np.percentile(boots, 97.5)), 3)]
    report["sign_blood_brighter_share"] = {f"{zone}/{m}": round(float((frame[frame.zone == zone][f"sign_{m}"] > 0).mean()), 3)
                                           for zone in ("scar", "healthy") for m in MODALITIES}
    atomic_write_json(report, OUT / "report.json")
    import json
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
