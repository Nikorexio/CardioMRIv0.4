"""Stage 7d: conformal risk control of false scar in normal patients.

Pre-registration: JOURNAL.md, "этап 7d — конформный контроль риска ложного рубца у норм; ПРЕДРЕГИСТРАЦИЯ".

Rule: a patient keeps its scar if S = log10 volume (mm^3) of its largest component is >= lambda.  For outer fold k the
calibration normals are the Case_N among its 84 training patients, each predicted by the stage-5c inner model that did
not see it; lambda_hat = inf{lambda : (n R_n(lambda) + 1) / (n + 1) <= alpha}.

    python -I scripts/v4_crc.py calibrate
    python -I scripts/v4_crc.py evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
import v4_ensemble_oof as e  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_nested_thresholds import load_cascade  # noqa: E402
from v4_scar_filter import outer_keep  # noqa: E402

V4 = e.V4
OUT = V4 / "crc"
NESTED = V4 / "cv_nested_s2026"
ALPHAS = (0.10, 0.20)


def largest_score(comps: pd.DataFrame, case_ids) -> pd.Series:
    """S per patient: log10 volume of the largest component; -inf without components."""
    s = comps.groupby("case_id").log_volume.max() if len(comps) else pd.Series(dtype=float)
    return pd.Series([float(s.get(c, -np.inf)) for c in case_ids], index=list(case_ids))


def crc_lambda(scores: np.ndarray, alpha: float) -> float:
    """Smallest lambda whose conformal risk bound on the calibration normals is <= alpha."""
    n = len(scores)
    grid = np.concatenate([[-np.inf], np.sort(np.unique(scores[np.isfinite(scores)])), [np.inf]])
    for lam in grid:                                   # risk is non-increasing in lambda
        risk = float(np.mean(scores >= lam)) if n else 0.0
        if (n * risk + 1) / (n + 1) <= alpha:
            return float(lam)
    return float(np.inf)


def command_calibrate(args) -> None:
    config, geometry, device = e.setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in range(5):
        split = json.loads((NESTED / f"fold_{fold}" / "split.json").read_text("utf-8"))
        thr = json.loads((V4 / "cv_nocmr_s2026" / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))
        crop = {"crop": detector(fold, config, device)}
        heldout = set(split["outer_split"]["heldout"])
        for j, part in enumerate(split["inner_parts"]):
            normals = [c for c in part if c.upper().startswith("CASE_N")]
            assert not set(normals) & heldout
            if not normals:
                continue
            model = load_cascade(NESTED / f"fold_{fold}" / f"inner_{j}" / "models", config, device)
            for case_id in normals:
                with torch.no_grad():
                    patient, comps = describe_case(index[case_id], {**model, **crop}, thr, geometry, device)
                volumes = [c["log_volume"] for c in comps]
                rows.append({"fold": fold, "inner": j, "case_id": case_id, "n_components": len(comps),
                             "score": max(volumes) if volumes else -np.inf})
        print(f"fold {fold}: {sum(r['fold'] == fold for r in rows)} calibration normals", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "calibration_normals.csv", index=False)


def system_tables() -> dict[str, tuple[pd.DataFrame, pd.DataFrame, np.ndarray]]:
    """(patients, components, keep-by-L2) of each base system on the 105 EMIDEC + MyoPS OOF patients."""
    sc.COLUMNS = list(FEATURES)
    out = {}
    for name, folder in (("s2026", V4 / "scar_filter" / "nocmr_s2026"), ("ens3", e.OUT / "ens3")):
        p = pd.read_csv(folder / "patients_oof.csv")
        c = pd.read_csv(folder / "components_oof.csv")
        p = p[p.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
        c = c[c.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
        keep, _ = outer_keep(c, p, "l2_A")
        out[name] = (p, c, keep)
    return out


def clopper(k: int, n: int) -> list[float]:
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return [round(k / n, 4), round(float(lo), 4), round(float(hi), 4)]


def command_evaluate(args) -> None:
    cal = pd.read_csv(OUT / "calibration_normals.csv")
    lam = {(f, a): crc_lambda(cal[cal.fold == f].score.to_numpy(float), a) for f in range(5) for a in ALPHAS}
    report = {"lambda": {f"{a}/fold{f}": lam[(f, a)] for (f, a) in lam},
              "n_calibration": cal.groupby("fold").size().to_dict(),
              "calibration_normals_with_scar": cal.groupby("fold").apply(lambda g: int(np.isfinite(g.score).sum())).to_dict(),
              "systems": {}}
    rng = np.random.default_rng(2026)
    for name, (p, c, keep_l2) in system_tables().items():
        score = largest_score(c, p.case_id).to_numpy()
        fold = p.fold.to_numpy()
        variants = {"raw": np.ones(len(c), bool), "L2": keep_l2}
        for base, keep in variants.items():
            dice_base = patient_dice(c, p, keep)
            # largest surviving component after the base step
            kept = c[keep]
            s_after = largest_score(kept, p.case_id).to_numpy()
            for a in ALPHAS:
                patient_keep = s_after >= np.array([lam[(f, a)] for f in fold])
                comp_keep = keep & c.case_id.map(dict(zip(p.case_id, patient_keep))).to_numpy(bool)
                dice = patient_dice(c, p, comp_keep)
                normal = ~p.has_true_scar.to_numpy(bool)
                path = ~normal
                fp = int(((dice < 0.5) & normal).sum())
                lost = int(((dice < 1e-6) & path).sum())
                diff = dice - dice_base
                boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10_000)]
                report["systems"][f"{name}+{base}+CRC(alpha={a})"] = {
                    "fp_normals": clopper(fp, int(normal.sum())), "alpha": a,
                    "lost_pathological": lost, "lost_pathological_base": int(((dice_base < 1e-6) & path).sum()),
                    "fp_normals_base": int(((dice_base < 0.5) & normal).sum()),
                    "dice_all": round(float(dice.mean()), 4), "dice_all_base": round(float(dice_base.mean()), 4),
                    "dice_path": round(float(dice[path].mean()), 4), "dice_path_base": round(float(dice_base[path].mean()), 4),
                    "delta_dice_all_vs_base": [round(float(diff.mean()), 4), round(float(np.percentile(boot, 2.5)), 4),
                                               round(float(np.percentile(boot, 97.5)), 4)]}
        report["systems"][f"{name}+L2 (reference)"] = {"dice_all": round(float(patient_dice(c, p, keep_l2).mean()), 4)}
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("calibrate", "evaluate"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"calibrate": command_calibrate, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
