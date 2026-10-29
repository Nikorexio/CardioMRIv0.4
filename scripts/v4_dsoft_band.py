"""Stage 11e, Dirichlet-specific (descriptive): does the predicted "ambiguity band" cover the expert scar contour?

Pre-registration: JOURNAL.md, "11d-0 + развитие Дирихле ...; ПРЕДРЕГИСТРАЦИЯ до кода".

For the 79 pathological OOF patients and each ensemble (ens3, edl_ens3, dsoft_ens3): ensemble scar probability in image
geometry (``predict_cascade``, detector v2 of the fold, as stage 5f); band = {0.25 <= p_scar <= 0.75}; expert contour =
GT scar pixels with a 4-neighbour GT myocardium pixel without scar.  Per patient: coverage = share of contour pixels in the
band; width = band pixels per contour pixel.  Output: ``outputs/v4/dsoft_band/{patients.csv, report.json}``.

    python -I scripts/v4_dsoft_band.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import decode_label, load_case, manifest_records  # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_cascade  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_ensemble_oof import ENSEMBLES, setup  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "dsoft_band"
NAMES = ("ens3", "edl_ens3", "dsoft_ens3")
B, SEED = 10_000, 2026


def contour(gt_scar: torch.Tensor, gt_myo: torch.Tensor) -> torch.Tensor:
    healthy = gt_myo & ~gt_scar
    near = torch.zeros_like(gt_scar)
    near[:, 1:] |= healthy[:, :-1]
    near[:, :-1] |= healthy[:, 1:]
    near[:, :, 1:] |= healthy[:, :, :-1]
    near[:, :, :-1] |= healthy[:, :, 1:]
    return gt_scar & near


def main() -> None:
    config, geometry, device = setup("cuda")
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    rows = {}
    for fold in range(5):
        split = json.loads((V4 / "cv_nocmr_s2026" / f"fold_{fold}" / "split.json").read_text("utf-8"))
        crop = detector(fold, config, device)
        cascades = {name: [{k: v for k, v in load_fold(V4 / run, fold, config, device).items() if k in ("myo", "scar")}
                           for run in ENSEMBLES[name]] for name in NAMES}
        for case_id in split["heldout"]:
            record = index.get(case_id)
            if record is None or record.dataset not in LGE or not record.has_scar:
                continue
            image, label, spacing = load_case(record, device)
            spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
            centre = locate_heart(image, spacing, crop, geometry["full_extent_mm"], geometry["full_size"], 0.5,
                                  geometry["percentile"], geometry["roi_rule"])
            gt_myo, gt_scar = decode_label(label, record.dataset)
            gt_myo, gt_scar = gt_myo.bool(), gt_scar.bool()
            edge = contour(gt_scar, gt_myo)
            n_edge = int(edge.sum())
            row = {"case_id": case_id, "dataset": record.dataset, "fold": fold, "contour_px": n_edge}
            for name in NAMES:
                with torch.no_grad():
                    p = predict_cascade(image, spacing, cascades[name], centre, geometry["roi_extent_mm"],
                                        geometry["roi_size"], geometry["percentile"]).scar
                band = (p >= 0.25) & (p <= 0.75)
                row[f"{name}_coverage"] = float((band & edge).sum()) / max(n_edge, 1)
                row[f"{name}_width"] = float(band.sum()) / max(n_edge, 1)
            rows[case_id] = row
        del cascades
        torch.cuda.empty_cache()
        print(f"fold {fold}: {len(rows)} patients", flush=True)
    frame = pd.DataFrame(rows.values())
    frame = frame[frame.contour_px > 0]
    rng = np.random.default_rng(SEED)
    report = {"n": int(len(frame))}
    for name in NAMES:
        report[name] = {m: round(float(frame[f"{name}_{m}"].mean()), 4) for m in ("coverage", "width")}
    for other in ("ens3", "edl_ens3"):
        for m in ("coverage", "width"):
            d = (frame[f"dsoft_ens3_{m}"] - frame[f"{other}_{m}"]).to_numpy()
            boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
            report[f"dsoft_minus_{other}_{m}"] = [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                                                  round(float(np.percentile(boots, 97.5)), 4)]
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
