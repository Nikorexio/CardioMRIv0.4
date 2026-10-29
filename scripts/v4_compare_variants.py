"""Paired out-of-fold comparison of stage-5 variants against a reference run (EMIDEC + MyoPS, 105).

Every variant is a CV run family ``outputs/v4/cv_<name>_s<seed>`` with filter results from
``v4_scar_filter.py evaluate-nocmr --variant <name>`` (``<name>_patient_dice.csv``).  Per patient the
metrics are averaged over the seeds given; differences variant - reference with a paired bootstrap
(10 000, seed 2026).

    python -I scripts/v4_compare_variants.py --reference nocmr --variants k1,k2,k3 --seeds 2026
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "outputs/v4"
KEYS = ["case_id", "dataset", "pathological"]


def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def raw(name: str, seeds) -> pd.DataFrame:
    f = pd.concat([pd.read_csv(V4 / f"cv_{name}_s{s}" / "oof_scores.csv").assign(seed=s) for s in seeds])
    f = f[f.dataset.isin(["EMIDEC", "MyoPS"])].assign(pathological=lambda d: d.case_group == "pathological")
    return f.groupby(KEYS)[["dice_myo", "dice_scar", "hd95_scar", "scar_pred_nonempty"]].mean()


def filtered(name: str, seeds) -> pd.Series:
    f = pd.read_csv(V4 / "scar_filter" / f"{name}_patient_dice.csv")
    f = f[(f.method == f"{name}+l2_A") & f.seed.isin(seeds) & f.dataset.isin(["EMIDEC", "MyoPS"])]
    f = f.assign(pathological=f.has_true_scar.astype(bool))
    return f.groupby(KEYS).dice.mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", default="nocmr")
    parser.add_argument("--variants", required=True)
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    names = [args.reference] + args.variants.split(",")
    raws = {n: raw(n, seeds) for n in names}
    fils = {n: filtered(n, seeds) for n in names}
    result = {"seeds": seeds, "reference": args.reference, "means": {}, "paired": {}}
    for n in names:
        r, f = raws[n], fils[n]
        path = r.index.get_level_values("pathological")
        result["means"][n] = {
            "dice_myo": round(r.dice_myo.mean(), 4),
            "dice_scar_path_raw": round(r.dice_scar[path].mean(), 4),
            "hd95_scar_path_raw": round(r.hd95_scar[path].replace(np.inf, np.nan).mean(), 2),
            "fp_rate_normals_raw": round(r.scar_pred_nonempty[~path].mean(), 4),
            "dice_scar_all_l2": round(f.mean(), 4),
            "dice_scar_path_l2": round(f[f.index.get_level_values("pathological")].mean(), 4)}
    ref_r, ref_f = raws[args.reference], fils[args.reference]
    for n in names[1:]:
        a, b = raws[n].align(ref_r, join="inner")
        assert len(a) == 105, (n, len(a))
        path = a.index.get_level_values("pathological")
        fa, fb = fils[n].align(ref_f, join="inner")
        result["paired"][f"{n}-{args.reference}"] = {
            "dice_scar_path_raw": bootstrap((a.dice_scar - b.dice_scar)[path].to_numpy()),
            "fp_rate_normals_raw": bootstrap((a.scar_pred_nonempty - b.scar_pred_nonempty)[~path].to_numpy()),
            "dice_scar_all_l2": bootstrap((fa - fb).to_numpy()),
            "dice_myo": bootstrap((a.dice_myo - b.dice_myo).to_numpy())}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
