"""Stage 11a pilot (1), CPU: are the C0 / T2 channels aligned with the LGE ROI and the labels?

Pre-registration: JOURNAL.md, "этап 11a — второй контраст C0 / T2 на входе каскада; ПРЕДРЕГИСТРАЦИЯ".

Builds the training cache with the aux-contrast switch on (25 MyoPS + 5 EMIDEC cv cases).  Checks: MyoPS flag = 1 and
channels in [0, 1]; EMIDEC channels all zero; per MyoPS patient, d' of the blood / myocardium border (bands of 2 px on
the ROI grid, GT myocardium vs GT LV blood resampled with the same window) on the LGE, C0 and T2 channels.  Misalignment
would drive d'(C0) towards 0; 11a-0 (native geometry) gave ~1.1 (C0) and ~1.0 (DE) away from scar.

    python -I scripts/v4_aux_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.aux_contrast import set_aux_contrast  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import blood_pool, build_physical_cache, load_case, manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.geometry import resample  # noqa: E402
from v4_cv import CENTRE_RULE, MANIFEST, PAD_MODE  # noqa: E402

OUT = ROOT / "outputs/v4/aux_check"


def dprime(a: np.ndarray, b: np.ndarray) -> float:
    pooled = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float(abs(b.mean() - a.mean()) / max(pooled, 1e-6))


def main() -> None:
    set_pad_mode(PAD_MODE)
    set_aux_contrast(True)
    records = manifest_records(MANIFEST, roles=("cv",), datasets=("MyoPS",))
    records += manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC",))[:5]
    cache = build_physical_cache(records, "cpu", 140.0, 192, 360.0, 256, (1.0, 99.0), with_full_frame=False,
                                 centre_rule=CENTRE_RULE)
    roi = cache.roi_image.numpy()
    report = {"shape": list(roi.shape), "patients": {}}
    cross = ndimage.generate_binary_structure(2, 1)
    for i, record in enumerate(records):
        idx = (cache.case_index == i).numpy()
        x = roi[idx]
        if record.dataset != "MyoPS":
            report["patients"][record.case_id] = {"aux_abs_sum": float(np.abs(x[:, 1:]).sum())}
            continue
        _, label, _ = load_case(record, "cpu")
        blood = resample(blood_pool(label, record.dataset).float(), cache.windows[i], nearest=True).numpy() > 0.5
        myo = cache.target[torch.from_numpy(idx)].numpy() > 0
        d = {"DE": [], "C0": [], "T2": []}
        for z in range(x.shape[0]):
            border = myo[z] & ndimage.binary_dilation(blood[z], cross)
            if border.sum() < 10:
                continue
            near = ndimage.distance_transform_edt(~border) <= 2
            m_band, b_band = myo[z] & near, blood[z] & near
            if m_band.sum() < 5 or b_band.sum() < 5:
                continue
            for c, name in enumerate(("DE", "C0", "T2")):
                d[name].append(dprime(x[z, c][m_band], x[z, c][b_band]))
        report["patients"][record.case_id] = {
            "flag_min": float(x[:, 3].min()), "aux_min": float(x[:, 1:3].min()), "aux_max": float(x[:, 1:3].max()),
            **{f"d_{k}": float(np.mean(v)) for k, v in d.items() if v}}
    my = [p for c, p in report["patients"].items() if c.startswith("MyoPS")]
    report["myops_mean_d"] = {k: round(float(np.mean([p[f"d_{k}"] for p in my])), 3) for k in ("DE", "C0", "T2")}
    report["myops_flag_all_one"] = all(p["flag_min"] == 1.0 for p in my)
    report["emidec_aux_zero"] = all(p["aux_abs_sum"] == 0.0 for c, p in report["patients"].items()
                                    if not c.startswith("MyoPS"))
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps({k: v for k, v in report.items() if k != "patients"}, indent=1))


if __name__ == "__main__":
    main()
