"""Stage 11h-2: label ambiguity -> estimated parameters, over 3 seeds, two noise types and the AHA endpoints.

Pre-registration: JOURNAL.md, "11h-2 — повтор по seed, крупнее сдвиг контура, шум серой зоны, κ50; ПРЕДРЕГИСТРАЦИЯ".

Single models; loss {std, edl}; level {0, ls2 (contour shift sd 1.46 mm), ls4 (2.9 mm), lg (grey-zone share sd 0.16)};
seeds 2026-2028.  Per OOF patient against the clean labels: transition width of m, u given m, mean u, Dice, signed
volume error, ECE, validation threshold, grey-zone blur (mean 1 - |2m - 1| over the GT grey zone, 11g-0 / label_noise
definition).  Patient effect = mean over seeds of (level - level 0, same seed and loss); bootstrap over patients.
AHA (v4_transmurality on the single-model masks): kappa_w5, kappa_50, sensitivity / specificity "> 50 %", the change
averaged over seeds, bootstrap over patients.  Output: ``outputs/v4/ambiguity_params2/``.

    python -I scripts/v4_ambiguity_params2.py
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
from cardiomri_gpu.datasets import class_target, decode_label, load_case, manifest_records  # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_cascade  # noqa: E402
from cardiomri_gpu.label_noise import grey_zone  # noqa: E402
from v4_ambiguity_params import M_BINS, ece  # noqa: E402
from v4_cv import MANIFEST, detector  # noqa: E402
from v4_dsoft_band import contour  # noqa: E402
from v4_ensemble_oof import setup  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402
from v4_stage11_compare import cubes, endpoints  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "ambiguity_params2"
SEEDS = (2026, 2027, 2028)
LEVELS = ("0", "ls2", "ls4", "lg")
B, SEED, MARGIN = 10_000, 2026, 0.02
METRICS = ("width", "u_given_m", "u_myo", "dice", "vol_err_ml", "ece", "grey_blur", "thr_scar")


def run_name(loss: str, level: str, seed: int) -> str:
    if level == "0":
        return f"cv_{'nocmr' if loss == 'std' else 'edl'}_s{seed}"
    return f"cv_{level}{'' if loss == 'std' else 'edl'}_s{seed}"


def measure(run: str, config, geometry, device, index) -> pd.DataFrame:
    path = OUT / "runs" / f"{run}.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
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
            s = int(seg.sum()) + int(gt_scar.sum())
            row = {"run": run, "case_id": case_id, "dataset": record.dataset, "pathological": bool(record.has_scar),
                   "thr_scar": float(thr["scar"]),
                   "dice": 1.0 if s == 0 else float(2 * int((seg & gt_scar).sum()) / s),
                   "vol_err_ml": float((int(seg.sum()) - int(gt_scar.sum())) * spacing[0] * spacing[1] * spacing[2] / 1e3),
                   "ece": ece(m[gt_myo].cpu().numpy(), gt_scar[gt_myo].float().cpu().numpy())}
            region = gt_myo | (pm >= thr["myo"])
            n_edge = int(contour(gt_scar, gt_myo).sum())
            row["width"] = float(((m >= 0.25) & (m <= 0.75)).sum()) / n_edge if n_edge else np.nan
            means = []
            for lo, hi in M_BINS:
                sel = region & (m >= lo) & (m < hi)
                means.append(float(u[sel].mean()) if int(sel.sum()) >= 20 else np.nan)
            row["u_given_m"] = float(np.mean(means)) if not np.isnan(means).any() else np.nan
            row["u_myo"] = float(u[region].mean())
            zone = grey_zone(class_target(label, record.dataset).cpu().numpy(), image.cpu().numpy().astype(np.float64),
                             (spacing[0], spacing[1]))
            if zone is not None:
                g = torch.from_numpy(zone[0]).to(m.device)
                row["grey_blur"] = float((1 - (2 * m[g] - 1).abs()).mean())
            else:
                row["grey_blur"] = np.nan
            rows.append(row)
        del nets, cascade
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def seed_mean_delta(frames: dict, loss: str, level: str, col: str) -> pd.Series:
    """Per patient: mean over seeds of (level - 0) for one metric (pathological patients)."""
    diffs = []
    for seed in SEEDS:
        a = frames[run_name(loss, level, seed)].set_index("case_id")
        b = frames[run_name(loss, "0", seed)].set_index("case_id")
        a, b = a[a.pathological], b[b.pathological]
        diffs.append((a[col] - b[col]).rename(seed))
    return pd.concat(diffs, axis=1).mean(axis=1, skipna=False).dropna()


def aha_delta(loss: str, level: str, rng) -> dict:
    """Change of the AHA endpoints (level - 0, same seed), averaged over seeds; bootstrap over patients."""
    pairs = []
    for seed in SEEDS:
        segs = {}
        for lv in (level, "0"):
            f = pd.read_csv(V4 / "transmurality" / f"single_{run_name(loss, lv, seed)}" / "segments.csv")
            segs[lv] = f[f.variant == "primary"]
        merged = segs[level].merge(segs["0"], on=["case_id", "segment"], suffixes=("_a", "_b"))
        pairs.append(merged)
    patients = sorted(set.intersection(*(set(p.case_id) for p in pairs)))
    cube_pairs = []
    for merged in pairs:
        merged = merged[merged.case_id.isin(patients)]
        ca = cubes(merged.rename(columns={"t_ref_a": "t_ref", "t_pred_a": "t_pred"}), patients)
        cb = cubes(merged.rename(columns={"t_ref_a": "t_ref", "t_pred_b": "t_pred"}).drop(columns=["t_pred_a"]),
                   patients)
        cube_pairs.append((ca, cb))

    def delta(idx) -> dict:
        out = {}
        for ca, cb in cube_pairs:
            ea = endpoints(ca[0][idx], ca[1][idx])
            eb = endpoints(cb[0][idx], cb[1][idx])
            for k in ea:
                out.setdefault(k, []).append(ea[k] - eb[k])
        return {k: float(np.mean(v)) for k, v in out.items()}

    point = delta(np.arange(len(patients)))
    draws = [delta(rng.integers(0, len(patients), len(patients))) for _ in range(2000)]
    return {k: [round(point[k], 4), round(float(np.percentile([d[k] for d in draws], 2.5)), 4),
                round(float(np.percentile([d[k] for d in draws], 97.5)), 4)] for k in point}


def main() -> None:
    config, geometry, device = setup("cuda")
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    frames = {}
    for loss in ("std", "edl"):
        for level in LEVELS:
            for seed in SEEDS:
                run = run_name(loss, level, seed)
                frames[run] = measure(run, config, geometry, device, index)
                print(f"{run}: {len(frames[run])} patients", flush=True)
    rng = np.random.default_rng(SEED)
    report = {}
    for loss in ("std", "edl"):
        block = {"means": {lv: {c: round(float(np.mean([frames[run_name(loss, lv, s)].query("pathological")[c].mean()
                                                        for s in SEEDS])), 4) for c in METRICS} for lv in LEVELS}}
        for level in LEVELS[1:]:
            sub = {}
            for col in METRICS:
                d = seed_mean_delta(frames, loss, level, col).to_numpy()
                boots = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
                per_seed = []
                for seed in SEEDS:
                    a = frames[run_name(loss, level, seed)].query("pathological")[col].mean()
                    b = frames[run_name(loss, "0", seed)].query("pathological")[col].mean()
                    per_seed.append(round(float(a - b), 4))
                sub[col] = {"delta": [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                                      round(float(np.percentile(boots, 97.5)), 4), int(len(d))],
                            "per_seed": per_seed}
            sub["T2_u_given_m_equivalent"] = bool(sub["u_given_m"]["delta"][1] >= -MARGIN
                                                  and sub["u_given_m"]["delta"][2] <= MARGIN)
            if level in ("ls2", "ls4"):
                sub["T1_width_increases"] = bool(sub["width"]["delta"][1] > 0)
            else:
                sub["T1g_grey_blur_increases"] = bool(sub["grey_blur"]["delta"][1] > 0)
            try:
                sub["aha"] = aha_delta(loss, level, rng)
            except FileNotFoundError as error:
                sub["aha"] = f"missing: {error.filename}"
            block[level] = sub
        report[loss] = block
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(frames.values()).to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
