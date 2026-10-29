"""Compare CV runs of the false-scar penalty (JOURNAL 2026-09-28).

Primary criterion (fixed before the runs): mean scar Dice over all 105 OOF patients,
no post-processing.  A gain is claimed only if the paired bootstrap 95 % interval of
the per-patient difference to the control run (same retraining, penalty 0) excludes 0.

    python scripts/compare_fp_runs.py --runs cv_freq,cv_fp_ctrl,cv_fp025,cv_fp100 --control cv_fp_ctrl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load(run: str) -> pd.DataFrame:
    frame = pd.read_csv(Path("outputs") / run / "summary" / "all_scores.csv")
    return frame.assign(run=run)


def paired_ci(a: np.ndarray, b: np.ndarray, samples: int, seed: int) -> tuple[float, float, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(diff), size=(samples, len(diff)))
    means = diff[index].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="cv_freq,cv_fp_ctrl,cv_fp025,cv_fp100")
    parser.add_argument("--control", default="cv_fp_ctrl")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--out", default="outputs/fp_penalty_comparison.csv")
    args = parser.parse_args()
    runs = [r for r in args.runs.split(",") if (Path("outputs") / r / "summary" /
                                                 "all_scores.csv").exists()]
    scores = pd.concat([load(r) for r in runs], ignore_index=True)

    rows = []
    control = scores[(scores.run == args.control) & (scores.cohort == "oof") &
                     (scores.variant == "raw")].set_index("case_id")
    for run in runs:
        for variant in ("raw", "postprocessed"):
            oof = scores[(scores.run == run) & (scores.cohort == "oof") &
                         (scores.variant == variant)].set_index("case_id")
            normal = oof[oof.case_group == "normal"]
            pathological = oof[oof.case_group == "pathological"]
            row = {"run": run, "variant": variant,
                   "oof_dice_scar_all": oof.dice_scar.mean(),
                   "oof_dice_scar_path": pathological.dice_scar.mean(),
                   "oof_fp_normals": f"{int(normal.scar_pred_nonempty.sum())}/{len(normal)}",
                   "oof_missed_path": int((~pathological.scar_pred_nonempty).sum()),
                   "oof_dice_myo": oof.dice_myo.mean(),
                   "oof_dice_scar_emidec": oof[oof.dataset == "EMIDEC"].dice_scar.mean(),
                   "oof_dice_scar_myops": oof[oof.dataset == "MyoPS"].dice_scar.mean()}
            if variant == "raw" and run != args.control and len(control):
                ids = control.index.intersection(oof.index)
                mean, low, high = paired_ci(oof.loc[ids, "dice_scar"].to_numpy(),
                                            control.loc[ids, "dice_scar"].to_numpy(),
                                            args.bootstrap, 2026)
                row.update({"diff_vs_control": mean, "ci_low": low, "ci_high": high})
                pmean, plow, phigh = paired_ci(
                    oof.loc[ids][oof.loc[ids].case_group == "pathological"].dice_scar.to_numpy(),
                    control.loc[ids][control.loc[ids].case_group == "pathological"]
                    .dice_scar.to_numpy(), args.bootstrap, 2026)
                row.update({"diff_path": pmean, "path_ci_low": plow, "path_ci_high": phigh})
            test = scores[(scores.run == run) & (scores.cohort == "emidec_test") &
                          (scores.variant == variant)]
            per_fold = test.groupby("fold").dice_scar.mean()
            row["test_dice_scar_all"] = f"{per_fold.mean():.4f} ± {per_fold.std():.4f}"
            row["test_dice_scar_path"] = test[test.case_group == "pathological"].dice_scar.mean()
            row["test_fp_normals"] = ",".join(
                str(int(v)) for v in test[test.case_group == "normal"]
                .groupby("fold").scar_pred_nonempty.sum())
            row["test_dice_myo"] = test.dice_myo.mean()
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
