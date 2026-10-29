"""Stage 3 summary: v4_base (3 seeds) against v1 (same 3 seeds) on out-of-fold patients.

Pre-registration: JOURNAL.md, "2026-10-16 (этап 3 — v4_base; ПРЕДРЕГИСТРАЦИЯ до обучения)".
Per patient, each metric is averaged over the 3 seeds of a system; v4 - v1 is compared on the 105
EMIDEC + MyoPS patients with a paired bootstrap (10 000, seed 2026).  CMR-MULTI has no v1 OOF.
No post-processing (raw cascade output); the component classifier is stage 4.

    python -I scripts/v4_compare_base.py [--out outputs/v4/compare_base]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiomri_gpu import paths  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V032 = paths.get("v032_root") / "outputs"
SEEDS = (2026, 2027, 2028)
V1_DIRS = {2026: V032 / "cv_freq", 2027: V032 / "review/seeds/s2027", 2028: V032 / "review/seeds/s2028"}
METRICS = ("dice_myo", "hd95_myo", "dice_scar", "hd95_scar", "scar_pred_nonempty")


def v1_scores(seed: int) -> pd.DataFrame:
    frames = [pd.read_csv(V1_DIRS[seed] / f"fold_{k}" / "scores.csv") for k in range(5)]
    frame = pd.concat(frames, ignore_index=True)
    return frame[(frame.cohort == "oof") & (frame.variant == "raw")].assign(seed=seed)


def v4_scores(seed: int) -> pd.DataFrame:
    return pd.read_csv(ROOT / f"outputs/v4/cv_base_s{seed}" / "oof_scores.csv").assign(seed=seed)


def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def describe(frame: pd.DataFrame) -> dict:
    path = frame[frame.case_group == "pathological"]
    normal = frame[frame.case_group == "normal"]
    out = {"n": int(frame.case_id.nunique()),
           "dice_myo": round(frame.dice_myo.mean(), 4), "hd95_myo": round(frame.hd95_myo.mean(), 3),
           "dice_scar_all": round(frame.dice_scar.mean(), 4),
           "dice_scar_path": round(path.dice_scar.mean(), 4) if len(path) else None,
           "hd95_scar_path": round(path.hd95_scar.replace(np.inf, np.nan).mean(), 2) if len(path) else None}
    if len(normal):
        per_seed = normal.groupby("seed").scar_pred_nonempty.sum()
        out["fp_normals_per_seed"] = f"{'/'.join(str(int(v)) for v in per_seed)} of {normal.case_id.nunique()}"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "outputs/v4/compare_base"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v4 = pd.concat([v4_scores(s) for s in SEEDS], ignore_index=True)
    v1 = pd.concat([v1_scores(s) for s in SEEDS], ignore_index=True)
    result: dict = {"seeds": list(SEEDS), "per_dataset": {}, "per_seed": {}, "paired_v4_minus_v1": {}}
    for name, frame in (("v4", v4), ("v1", v1)):
        for dataset, sub in frame.groupby("dataset"):
            result["per_dataset"][f"{name}/{dataset}"] = describe(sub)
        both = frame[frame.dataset.isin(["EMIDEC", "MyoPS"])]
        result["per_dataset"][f"{name}/EMIDEC+MyoPS"] = describe(both)
        result["per_seed"][name] = {
            int(s): {"dice_myo": round(g.dice_myo.mean(), 4),
                     "dice_scar_path": round(g[g.case_group == "pathological"].dice_scar.mean(), 4)}
            for s, g in both.groupby("seed")}
    # paired comparison on the same 105 patients, seed-averaged per patient
    keys = ["case_id", "dataset", "case_group"]
    a = v4[v4.dataset.isin(["EMIDEC", "MyoPS"])].groupby(keys)[list(METRICS)].mean()
    b = v1.groupby(keys)[list(METRICS)].mean()
    a, b = a.align(b, join="inner")
    assert len(a) == 105, len(a)
    finite = lambda s: s.replace(np.inf, np.nan)  # noqa: E731
    for metric in ("dice_myo", "hd95_myo", "dice_scar"):
        result["paired_v4_minus_v1"][f"{metric}/all"] = bootstrap((a[metric] - b[metric]).to_numpy())
    path = a.index.get_level_values("case_group") == "pathological"
    result["paired_v4_minus_v1"]["dice_scar/pathological"] = bootstrap(
        (a.dice_scar[path] - b.dice_scar[path]).to_numpy())
    d = (finite(a.hd95_scar[path]) - finite(b.hd95_scar[path])).dropna().to_numpy()
    result["paired_v4_minus_v1"]["hd95_scar/pathological (finite)"] = bootstrap(d)
    for dataset in ("EMIDEC", "MyoPS"):
        sel = (a.index.get_level_values("dataset") == dataset) & path
        result["paired_v4_minus_v1"][f"dice_scar/pathological/{dataset}"] = bootstrap(
            (a.dice_scar[sel] - b.dice_scar[sel]).to_numpy())
    normal = ~path
    result["paired_v4_minus_v1"]["fp_rate_normals"] = bootstrap(
        (a.scar_pred_nonempty[normal] - b.scar_pred_nonempty[normal]).to_numpy())
    pd.concat({"v4": a, "v1": b}, axis=1).to_csv(out / "patient_seed_means.csv")
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
