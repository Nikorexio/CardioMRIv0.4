"""Patient-level scar presence rule (post-processing of the scar map).

Moved here from ``scripts/scar_postprocess.py`` so the stand-alone script and
the cross-validation runner apply *the same* rule with the same code.  See that
script's docstring for the rationale and the leakage controls, and REPORT.md
section 10.4 for the numbers.

In short: a patient keeps its predicted scar only if the **largest** predicted
scar component is large enough (in mm^3, not voxels) and spans enough slices;
otherwise all of that patient's scar is removed.  The thresholds come from the
gap between false components (normal patients) and true ones (pathological
patients) on the data the rule is allowed to see -- never on the data it is
evaluated on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from .datasets import decode_label, load_case
from .aux_contrast import load_aux
from .inference import DEFAULT_ROI_RULE, locate_heart, predict_volume_physical
from .metrics import absolute_volume_difference, dice, hd95

STRUCTURE = np.ones((3, 3, 3), dtype=bool)      # 26-connectivity in (H, W, S)


def voxel_volume(spacing) -> float:
    values = [float(s) for s in spacing] + [1.0, 1.0, 1.0]
    return values[0] * values[1] * values[2]


def training_volume_cap(records, device) -> tuple[float, dict]:
    """Half of the smallest 'largest true scar component' among train patients.

    Computed from training **labels** only, in mm^3.
    """
    largest = []
    for record in records:
        if record.split != "train":
            continue
        _, label, spacing = load_case(record, device)
        _, gt_scar = decode_label(label, record.dataset)
        volume = gt_scar.permute(1, 2, 0).cpu().numpy()
        if not volume.any():
            continue
        components, count = ndimage.label(volume, structure=STRUCTURE)
        sizes = np.bincount(components.ravel())[1:]
        largest.append(float(sizes.max()) * voxel_volume(spacing))
    return 0.5 * min(largest), {"n_train_pathological": len(largest),
                                "min_largest_component_mm3": min(largest),
                                "median_largest_component_mm3": float(np.median(largest))}


@torch.no_grad()
def predict_and_describe(record, models, thresholds, geometry, device):
    """Predictions in original geometry plus features of every scar component."""
    image, label, spacing = load_case(record, device)
    centre = locate_heart(image, spacing, models["crop"], geometry["full_extent_mm"],
                          geometry["full_size"], 0.5, geometry["percentile"],
                          geometry.get("roi_rule", DEFAULT_ROI_RULE))
    prediction = predict_volume_physical(image, spacing, models, "fib",
                                         geometry["roi_extent_mm"], geometry["roi_size"],
                                         geometry["full_extent_mm"], geometry["full_size"],
                                         geometry["percentile"], centre,
                                         myo_mode=geometry.get("myo_mode", "myosegnet"),
                                         aux=load_aux(record, device))
    as_volume = lambda t: t.permute(1, 2, 0).contiguous()  # noqa: E731
    myocardium = as_volume(prediction.myocardium >= thresholds["myo"])
    scar_probability = as_volume(prediction.scar)
    scar = scar_probability >= thresholds["scar"]
    uncertainty = as_volume(prediction.uncertainty)
    gt_myo, gt_scar = decode_label(label, record.dataset)

    scar_np = scar.cpu().numpy()
    components, count = ndimage.label(scar_np, structure=STRUCTURE)
    unit = voxel_volume(spacing)
    features = []
    if count:
        labels_t = torch.from_numpy(components).to(device)
        for index in range(1, count + 1):
            selector = labels_t == index
            features.append({
                "component": index,
                "slices": int(selector.any(dim=0).any(dim=0).sum()),
                "volume_mm3": float(selector.sum()) * unit,
                "mean_prob": float(scar_probability[selector].mean()),
                "max_prob": float(scar_probability[selector].max()),
                "mean_unc": float(uncertainty[selector].mean()),
            })
    return {
        "record": record, "spacing": spacing, "unit_mm3": unit,
        "myocardium": myocardium, "scar": scar, "gt_myo": as_volume(gt_myo),
        "gt_scar": as_volume(gt_scar), "components": features,
        "has_true_scar": bool(gt_scar.any()),
    }


def decide(case: dict, v_min: float, gate: str, level: float, min_slices: int = 1) -> bool:
    """True -> keep the patient's scar, False -> declare no scar."""
    if not case["components"]:
        return False
    largest = max(case["components"], key=lambda c: c["volume_mm3"])
    if largest["volume_mm3"] < v_min:
        return False
    if largest.get("slices", 1) < min_slices:
        return False
    if gate == "prob":
        return largest["mean_prob"] >= level
    if gate == "unc":
        return largest["mean_unc"] <= level
    return True


def patient_scar_dice(case: dict, keep: bool) -> float:
    predicted = case["scar"] if keep else torch.zeros_like(case["scar"])
    return dice(predicted, case["gt_scar"])


def margin_rule(cases) -> tuple[dict, dict]:
    """Margin rule from the class gap on train+val, stated before test is scored.

    For every train/val patient the largest predicted scar component is taken.
    If the largest *false* component (normal patients) is smaller than the
    smallest *true* one (pathological patients), ``v_min`` is placed at the
    geometric mean of the gap -- equidistant from both classes in log-volume.
    ``min_slices`` is one more than the widest false component, provided no true
    scar is that thin.  Both are pure functions of train+val.
    """
    false_parts, true_parts = [], []
    for case in cases:
        if not case["components"]:
            continue
        largest = max(case["components"], key=lambda c: c["volume_mm3"])
        (true_parts if case["has_true_scar"] else false_parts).append(largest)
    min_true_volume = min(c["volume_mm3"] for c in true_parts)
    min_true_slices = min(c["slices"] for c in true_parts)
    if not false_parts:
        # No false component in the data the rule may see: there is no evidence
        # that suppression is needed, so none is applied.
        rule = {"gate": "none", "v_min_mm3": 0.0, "level": 0.0, "min_slices": 1}
        return rule, {"n_false": 0, "n_true": len(true_parts),
                      "min_true_volume_mm3": min_true_volume,
                      "min_true_slices": min_true_slices,
                      "volume_gap_exists": False, "slice_gap_exists": False,
                      "note": "no false components -> identity rule"}
    max_false_volume = max(c["volume_mm3"] for c in false_parts)
    max_false_slices = max(c["slices"] for c in false_parts)
    # Each criterion is used only if it separates the classes cleanly on the
    # allowed data.  Without a gap there is no threshold that is safe for true
    # scars, and an unsafe one (e.g. "at least the smallest true scar") can
    # delete most real scars -- seen on an under-trained model in the CV smoke test.
    v_min = (float(np.sqrt(max_false_volume * min_true_volume))
             if max_false_volume < min_true_volume else 0.0)
    min_slices = max_false_slices + 1 if max_false_slices < min_true_slices else 1
    evidence = {"n_false": len(false_parts), "n_true": len(true_parts),
                "max_false_volume_mm3": max_false_volume, "min_true_volume_mm3": min_true_volume,
                "max_false_slices": max_false_slices, "min_true_slices": min_true_slices,
                "volume_gap_exists": max_false_volume < min_true_volume,
                "slice_gap_exists": max_false_slices < min_true_slices}
    return {"gate": "none", "v_min_mm3": v_min, "level": 0.0, "min_slices": int(min_slices)}, evidence


def score(cases, rule: dict | None) -> pd.DataFrame:
    rows = []
    for case in cases:
        keep = True if rule is None else decide(case, rule["v_min_mm3"], rule["gate"],
                                                rule["level"], rule.get("min_slices", 1))
        scar = case["scar"] if keep else torch.zeros_like(case["scar"])
        spacing = tuple(float(s) for s in (list(case["spacing"]) + [1.0, 1.0, 1.0])[:3])
        record = case["record"]
        rows.append({
            "dataset": record.dataset, "case_id": record.case_id,
            "case_group": "pathological" if case["has_true_scar"] else "normal",
            "scar_kept": bool(keep and bool(case["scar"].any())),
            "dice_scar": dice(scar, case["gt_scar"]),
            "hd95_scar": hd95(scar, case["gt_scar"], spacing),
            "avd_scar": absolute_volume_difference(scar, case["gt_scar"]),
            "dice_myo": dice(case["myocardium"], case["gt_myo"]),
            "hd95_myo": hd95(case["myocardium"], case["gt_myo"], spacing),
            "avd_myo": absolute_volume_difference(case["myocardium"], case["gt_myo"]),
            "scar_pred_nonempty": bool(scar.any()),
        })
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame, label: str) -> dict:
    out = {"variant": label}
    for dataset in ("EMIDEC", "MyoPS"):
        sub = frame[frame.dataset == dataset]
        if sub.empty:
            continue
        pathological = sub[sub.case_group == "pathological"]
        normal = sub[sub.case_group == "normal"]
        out[f"{dataset}_dice_scar_all"] = float(sub.dice_scar.mean())
        out[f"{dataset}_dice_scar_pathological"] = float(pathological.dice_scar.mean())
        out[f"{dataset}_hd95_scar_pathological"] = float(pathological.hd95_scar.mean())
        out[f"{dataset}_avd_scar_pathological"] = float(pathological.avd_scar.mean())
        out[f"{dataset}_missed_pathological"] = int((~pathological.scar_pred_nonempty).sum())
        if len(normal):
            out[f"{dataset}_fp_normals"] = f"{int(normal.scar_pred_nonempty.sum())}/{len(normal)}"
    return out
