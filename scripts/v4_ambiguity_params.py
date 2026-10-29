"""Stage 11h: how controlled annotation ambiguity shifts the estimated Dirichlet parameters (out-of-fold, clean GT).

Pre-registration: JOURNAL.md, "теория: неоднозначность разметки ↔ параметры Дирихле; этап 11h ...; ПРЕДРЕГИСТРАЦИЯ".

Single models (seed 2026), per loss {std, edl} and label-shift SD {0, 0.73, 1.46 mm}.  Per OOF patient (clean labels):
transition width of m (pixels of {0.25 <= m <= 0.75} per GT-contour pixel), u given m (mean u in m-bins 0.25-0.4,
0.4-0.6, 0.6-0.75 inside the GT or predicted myocardium, equal-weight mean; each bin >= 20 px), scar Dice, signed volume
error (ml), ECE of p_scar in the GT myocardium (15 bins), and the validation thresholds.
T1: width(1.46) - width(0) > 0 (CI).  T2: CI of u|m(1.46) - u|m(0) inside [-0.02, +0.02].
Output: ``outputs/v4/ambiguity_params/{patients.csv, report.json}``.

    python -I scripts/v4_ambiguity_params.py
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
from v4_cv import MANIFEST, detector  # noqa: E402
from v4_dsoft_band import contour  # noqa: E402
from v4_ensemble_oof import setup  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "ambiguity_params"
RUNS = {"std": {0.0: "cv_nocmr_s2026", 0.73: "cv_ls1_s2026", 1.46: "cv_ls2_s2026"},
        "edl": {0.0: "cv_edl_s2026", 0.73: "cv_ls1edl_s2026", 1.46: "cv_ls2edl_s2026"}}
M_BINS = ((0.25, 0.4), (0.4, 0.6), (0.6, 0.75))
B, SEED, MARGIN = 10_000, 2026, 0.02


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.sum() * abs(p[sel].mean() - y[sel].mean())
    return float(total / max(len(p), 1))


def main() -> None:
    config, geometry, device = setup("cuda")
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    rows = []
    for loss, by_sd in RUNS.items():
        for sd, run in by_sd.items():
            for fold in range(5):
                split = json.loads((V4 / run / f"fold_{fold}" / "split.json").read_text("utf-8"))
                thr = json.loads((V4 / run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
                nets = load_fold(V4 / run, fold, config, device)
                cascade = [{"myo": nets["myo"], "scar": nets["scar"]}]
                crop = detector(fold, config, device)
                for case_id in split["heldout"]:
                    record = index.get(case_id)
                    if record is None:
                        continue
                    image, label, spacing = load_case(record, device)
                    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
                    centre = locate_heart(image, spacing, crop, geometry["full_extent_mm"], geometry["full_size"], 0.5,
                                          geometry["percentile"], geometry["roi_rule"])
                    with torch.no_grad():
                        pred = predict_cascade(image, spacing, cascade, centre, geometry["roi_extent_mm"],
                                               geometry["roi_size"], geometry["percentile"])
                    gt_myo, gt_scar = (t.bool() for t in decode_label(label, record.dataset))
                    m, u, pm = pred.scar.float(), pred.uncertainty.float(), pred.myocardium.float()
                    seg = m >= thr["scar"]
                    voxel_ml = spacing[0] * spacing[1] * spacing[2] / 1000.0
                    s = int(seg.sum()) + int(gt_scar.sum())
                    row = {"loss": loss, "sd": sd, "case_id": case_id, "dataset": record.dataset,
                           "pathological": bool(record.has_scar), "fold": fold,
                           "thr_scar": float(thr["scar"]), "thr_myo": float(thr["myo"]),
                           "dice": 1.0 if s == 0 else float(2 * int((seg & gt_scar).sum()) / s),
                           "vol_err_ml": float((int(seg.sum()) - int(gt_scar.sum())) * voxel_ml)}
                    region = gt_myo | (pm >= thr["myo"])
                    row["ece"] = ece(m[gt_myo].cpu().numpy(), gt_scar[gt_myo].float().cpu().numpy())
                    edge = contour(gt_scar, gt_myo)
                    n_edge = int(edge.sum())
                    band = (m >= 0.25) & (m <= 0.75)
                    row["width"] = float(band.sum()) / n_edge if n_edge else np.nan
                    means = []
                    for lo, hi in M_BINS:
                        sel = region & (m >= lo) & (m < hi)
                        means.append(float(u[sel].mean()) if int(sel.sum()) >= 20 else np.nan)
                    row.update({f"u_bin{i}": v for i, v in enumerate(means)})
                    row["u_given_m"] = float(np.mean(means)) if not np.isnan(means).any() else np.nan
                    row["u_myo"] = float(u[region].mean())
                    rows.append(row)
                del nets, cascade
                torch.cuda.empty_cache()
            print(f"{loss} sd {sd}: {sum(1 for r in rows if r['loss'] == loss and r['sd'] == sd)} patients", flush=True)
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)

    def paired(a: pd.DataFrame, b: pd.DataFrame, col: str) -> list[float]:
        merged = a.set_index("case_id")[col].to_frame("a").join(b.set_index("case_id")[col].to_frame("b")).dropna()
        d = (merged.a - merged.b).to_numpy()
        boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
        return [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                round(float(np.percentile(boots, 97.5)), 4), int(len(d))]

    report = {}
    for loss in RUNS:
        f = frame[(frame.loss == loss) & frame.pathological]
        level = {sd: f[f.sd == sd] for sd in RUNS[loss]}
        block = {"means": {str(sd): {c: round(float(g[c].mean()), 4)
                                     for c in ("width", "u_given_m", "u_myo", "dice", "vol_err_ml", "ece", "thr_scar")}
                           for sd, g in level.items()}}
        for col in ("width", "u_given_m", "u_myo", "dice", "vol_err_ml", "ece"):
            block[f"{col}_1.46_minus_0"] = paired(level[1.46], level[0.0], col)
            block[f"{col}_0.73_minus_0"] = paired(level[0.73], level[0.0], col)
        block["T1_width_increases"] = bool(block["width_1.46_minus_0"][1] > 0)
        d = block["u_given_m_1.46_minus_0"]
        block["T2_u_given_m_equivalent"] = bool(d[1] >= -MARGIN and d[2] <= MARGIN)
        block["thresholds_by_fold"] = {str(sd): sorted(set(round(t, 3) for t in g.thr_scar)) for sd, g in level.items()}
        report[loss] = block
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
