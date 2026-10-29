"""Patient-level statistics: bootstrap CIs, paired effects, publication comparison.

Conventions are copied from ``cardiomri/cpu_reproduction.py`` so the GPU tables
line up column-for-column with the archived CPU ones:

* percentile bootstrap of the mean, ``B = 10 000``, seed 2026;
* EMIDEC scar analysed both over all test patients and over the pathological ones
  only, with the false-positive case fraction reported for the normal ones;
* paired effects of the cascade against each control on the same patients;
* comparison against the published reference values with the pre-registered
  tolerances (Dice 0.01/0.02, HD95 1/2 mm, AVD 10 %/20 %).

The bootstrap resampling itself runs on the device, which is what turns a
minutes-long CPU step into a sub-second one.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
import torch

FIBRO = "FibroSegNet"
METRICS = ["dice_myo", "dice_scar", "hd95_myo", "hd95_scar", "avd_myo", "avd_scar"]

#: Published reference values (``cardiomri.reference_results.tables``, row
#: ``FibroSegNet``).  Kept as data, not re-derived, so the comparison is against
#: the same numbers the CPU experiment used.
PUBLICATION_REFERENCE: dict[tuple[str, str], float] = {
    ("EMIDEC", "dice_myo"): 0.891,
    ("EMIDEC", "dice_scar"): 0.845,
    ("EMIDEC", "hd95_myo"): 8.7,
    ("EMIDEC", "avd_myo"): 1198.0,
    ("MyoPS", "dice_myo"): 0.860,
    ("MyoPS", "dice_scar"): 0.786,
    ("MyoPS", "hd95_myo"): 9.9,
    ("MyoPS", "hd95_scar"): 7.6,
    ("MyoPS", "avd_scar"): 1507.0,
}


def bootstrap_ci(values: Iterable[float], samples: int = 10_000, seed: int = 2026,
                 device: torch.device | str = "cpu") -> tuple[float, float, float]:
    """Percentile bootstrap of the mean; non-finite entries are dropped."""
    tensor = torch.as_tensor(list(values), dtype=torch.float64)
    tensor = tensor[torch.isfinite(tensor)]
    if tensor.numel() == 0:
        return float("nan"), float("nan"), float("nan")
    tensor = tensor.to(device)
    generator = torch.Generator(device=tensor.device)
    generator.manual_seed(int(seed))
    index = torch.randint(0, tensor.numel(), (int(samples), tensor.numel()),
                          generator=generator, device=tensor.device)
    means = tensor[index].mean(dim=1)
    return (float(tensor.mean()), float(torch.quantile(means, 0.025)),
            float(torch.quantile(means, 0.975)))


def bootstrap_tables(emidec: pd.DataFrame, myops: pd.DataFrame, seed: int = 2026,
                     samples: int = 10_000, device: torch.device | str = "cpu"
                     ) -> pd.DataFrame:
    rows: list[list[object]] = []
    for dataset, frame in (("EMIDEC", emidec), ("MyoPS", myops)):
        if frame.empty:
            continue
        for model, group in frame.groupby("model", sort=True):
            for metric in METRICS:
                mean, low, high = bootstrap_ci(group[metric], samples, seed, device)
                rows.append([dataset, "all", model, metric, mean, low, high, len(group)])
            if dataset == "EMIDEC" and "case_group" in group:
                pathological = group[group["case_group"] == "pathological"]
                normal = group[group["case_group"] == "normal"]
                for metric in ("dice_scar", "hd95_scar", "avd_scar"):
                    mean, low, high = bootstrap_ci(pathological[metric], samples, seed, device)
                    rows.append([dataset, "pathological_only", model, metric, mean, low,
                                 high, len(pathological)])
                if len(normal):
                    fraction = float(normal["scar_pred_nonempty"].astype(float).mean())
                    rows.append([dataset, "normal_only", model,
                                 "scar_false_positive_case_fraction", fraction,
                                 float("nan"), float("nan"), len(normal)])
    return pd.DataFrame(rows, columns=["dataset", "scope", "model", "metric", "measured",
                                       "ci95_lo", "ci95_hi", "n"])


def paired_effects(emidec: pd.DataFrame, myops: pd.DataFrame, primary: str = FIBRO,
                   controls: Sequence[str] = (), myops_control: str | None = None,
                   seed: int = 2026, samples: int = 10_000,
                   device: torch.device | str = "cpu") -> pd.DataFrame:
    rows: list[list[object]] = []
    for control in controls:
        scopes = [("all", emidec)]
        if "case_group" in emidec:
            scopes.append(("pathological_only",
                           emidec[emidec["case_group"] == "pathological"]))
        for scope, frame in scopes:
            metrics = (["dice_myo", "hd95_myo"] if scope == "all"
                       else ["dice_scar", "hd95_scar"])
            for metric in metrics:
                pivot = frame.pivot(index="case_id", columns="model", values=metric)
                if primary not in pivot or control not in pivot:
                    continue
                delta = (pivot[primary] - pivot[control]).dropna()
                mean, low, high = bootstrap_ci(delta, samples, seed, device)
                rows.append(["EMIDEC", scope, f"{primary} - {control}", metric,
                             mean, low, high, len(delta)])
    if myops_control and not myops.empty:
        for metric in ("dice_myo", "dice_scar", "hd95_myo", "hd95_scar"):
            pivot = myops.pivot(index="case_id", columns="model", values=metric)
            if primary not in pivot or myops_control not in pivot:
                continue
            delta = (pivot[primary] - pivot[myops_control]).dropna()
            mean, low, high = bootstrap_ci(delta, samples, seed, device)
            rows.append(["MyoPS", "all", f"{primary} - {myops_control}", metric,
                         mean, low, high, len(delta)])
    return pd.DataFrame(rows, columns=["dataset", "scope", "comparison", "metric",
                                       "effect", "ci95_lo", "ci95_hi", "n"])


def _status(metric: str, delta: float, relative: float) -> tuple[str, str]:
    if metric.startswith("dice"):
        tolerance = "|d|<=0.01 PASS; <=0.02 REVIEW"
        return ("PASS" if abs(delta) <= 0.01 else
                "REVIEW" if abs(delta) <= 0.02 else "FAIL"), tolerance
    if metric.startswith("hd95"):
        tolerance = "|d|<=1 mm PASS; <=2 mm REVIEW"
        return ("PASS" if abs(delta) <= 1 else
                "REVIEW" if abs(delta) <= 2 else "FAIL"), tolerance
    tolerance = "|d_rel|<=10% PASS; <=20% REVIEW"
    return ("PASS" if abs(relative) <= 0.10 else
            "REVIEW" if abs(relative) <= 0.20 else "FAIL"), tolerance


def publication_comparison(emidec: pd.DataFrame, myops: pd.DataFrame,
                           bootstrap: pd.DataFrame, primary: str = FIBRO,
                           evidence_level: str = "REAL_PATIENT_GPU_NONEXACT",
                           note: str = "") -> pd.DataFrame:
    rows: list[list[object]] = []
    for (dataset, metric), reference in PUBLICATION_REFERENCE.items():
        frame = emidec if dataset == "EMIDEC" else myops
        if frame.empty or primary not in set(frame["model"]):
            continue
        measured = float(frame[frame["model"] == primary][metric].mean())
        delta = measured - reference
        relative = delta / abs(reference)
        selector = bootstrap[(bootstrap.dataset == dataset) & (bootstrap.scope == "all")
                             & (bootstrap.model == primary) & (bootstrap.metric == metric)]
        low = float(selector.iloc[0].ci95_lo) if len(selector) else float("nan")
        high = float(selector.iloc[0].ci95_hi) if len(selector) else float("nan")
        status, tolerance = _status(metric, delta, relative)
        rows.append([dataset, primary, "all", metric, reference, measured, delta,
                     relative, low, high, tolerance, status, evidence_level, note])
    return pd.DataFrame(rows, columns=[
        "dataset", "model", "scope", "metric", "reference", "measured", "delta",
        "relative_delta", "ci95_lo", "ci95_hi", "tolerance", "status_vs_publication",
        "evidence_level", "comparability_note"])


def compare_runs(a: pd.DataFrame, b: pd.DataFrame, label_a: str = "cpu",
                 label_b: str = "gpu", keys: Sequence[str] = ("dataset", "case_id", "model")
                 ) -> pd.DataFrame:
    """Join two patient-level result tables and report per-metric differences.

    This is the table that answers "what changed between the CPU run and the GPU
    run" at the level a reviewer cares about: the same patient, the same model,
    two devices.
    """
    merged = a.merge(b, on=list(keys), suffixes=(f"_{label_a}", f"_{label_b}"))
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        left = merged[f"{metric}_{label_a}"].astype(float)
        right = merged[f"{metric}_{label_b}"].astype(float)
        difference = right - left
        rows.append({
            "metric": metric,
            f"mean_{label_a}": float(left.mean()),
            f"mean_{label_b}": float(right.mean()),
            "mean_delta": float(difference.mean()),
            "max_abs_delta": float(difference.abs().max()),
            "n": int(len(difference)),
        })
    return pd.DataFrame(rows)
