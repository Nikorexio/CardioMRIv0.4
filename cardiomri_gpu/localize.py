"""Heart localisation rules on top of CropNet -- candidates for a robust ROI centre.

:func:`cardiomri_gpu.inference.locate_heart` takes the connected component of the
stack-maximum map that holds the single strongest response.  That rule fixes the
"union bounding box" failure (REPORT §8), but it still trusts one pixel: a hot
spot outside the heart wins over a large, persistent heart component with a
slightly lower peak.  Cross-validation measured the consequence -- about 5 % of
EMIDEC patients receive a ROI 30-180 mm away from the heart.

This module factors the rule into two steps so alternatives can be compared on
equal terms:

1. :func:`detector_probability` -- per-slice CropNet probabilities on the common
   physical frame, averaged over any number of detectors (an ensemble of one is
   the current behaviour);
2. :func:`candidate_components` + :func:`locate` -- every connected component of
   the thresholded stack maximum is described (area, probability mass, slice
   persistence, peak), and a rule picks one.

The ``myo`` rules additionally ask MyoSegNet which candidate window actually
contains myocardium.  ``freq`` works on a different map: the fraction of slices
on which the detector fires, where a one-slice outlier cannot merge with the
heart.  Everything is plain inference: no rule is trained.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from .datasets import percentile_scale, window_scale  # noqa: F401
from .geometry import (PhysicalWindow, centred_window, frame_window, mask_centre, resample,
                       window_to_source)

RULES = ("peak", "mass", "persist", "plausible", "myo", "myo_recentre", "freq", "myo_iter")
EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class Component:
    index: int
    area_px: int
    mass: float                 # sum of the stack-maximum probability
    persistence: float          # sum of the slice-mean probability
    peak: float
    centre: tuple[float, float]  # bbox centre, frame pixel coordinates (y, x)
    mask: torch.Tensor = field(repr=False)


@torch.no_grad()
def detector_probability(image: torch.Tensor, spacing: Sequence[float],
                         crop_nets: Sequence[nn.Module], full_extent_mm: float = 360.0,
                         full_size: int = 256,
                         percentile: tuple[float, float] = (1.0, 99.0)
                         ) -> tuple[PhysicalWindow, torch.Tensor]:
    """``(frame, P)`` with ``P`` the ``(S, F, F)`` probability, mean over detectors."""
    frame = frame_window(image.shape[-2:], spacing, full_extent_mm, full_size)
    resampled = window_scale(image, frame, percentile).unsqueeze(1)
    total = None
    for net in crop_nets:
        probability = torch.sigmoid(net.eval()(resampled).float())[:, 0]
        total = probability if total is None else total + probability
    return frame, total / float(len(crop_nets))


def candidate_components(probability: torch.Tensor, threshold: float = 0.5
                         ) -> list[Component]:
    """8-connected components of ``amax_s P >= threshold`` with their descriptors."""
    stack_max = probability.amax(dim=0)
    stack_mean = probability.mean(dim=0)
    mask = (stack_max >= float(threshold)).cpu().numpy()
    labels, count = ndimage.label(mask, structure=EIGHT)
    if count == 0:
        return []
    labels_t = torch.from_numpy(labels).to(probability.device)
    out = []
    for index in range(1, count + 1):
        selector = labels_t == index
        out.append(Component(index=index, area_px=int(selector.sum()),
                             mass=float(stack_max[selector].sum()),
                             persistence=float(stack_mean[selector].sum()),
                             peak=float(stack_max[selector].max()),
                             centre=mask_centre(selector), mask=selector))
    return out


@torch.no_grad()
def myocardium_score(image: torch.Tensor, spacing: Sequence[float], centre_src,
                     myo_net: nn.Module, roi_extent_mm: float = 140.0, roi_size: int = 192,
                     percentile: tuple[float, float] = (1.0, 99.0)
                     ) -> tuple[float, torch.Tensor, PhysicalWindow]:
    """Predicted myocardium volume (mm^2 x slices) in the window at ``centre_src``."""
    window = centred_window(centre_src[0], centre_src[1], spacing, roi_extent_mm, roi_size)
    roi = window_scale(image, window, percentile).unsqueeze(1)
    myo = torch.softmax(myo_net.eval()(roi).float(), dim=1)[:, 1]
    score = float((myo >= 0.5).sum()) * window.pitch_mm ** 2
    return score, myo, window


def recentre_on_myocardium(myo: torch.Tensor, window: PhysicalWindow
                           ) -> tuple[float, float] | None:
    """Source-pixel centre of the bbox of the largest predicted myocardium component."""
    mask = (myo >= 0.5).any(dim=0).cpu().numpy()
    labels, count = ndimage.label(mask, structure=EIGHT)
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    largest = torch.from_numpy(labels == int(np.argmax(sizes)) + 1)
    y, x = mask_centre(largest)
    return window_to_source(window, y, x)


@torch.no_grad()
def locate(image: torch.Tensor, spacing: Sequence[float], crop_nets: Sequence[nn.Module],
           rule: str = "peak", myo_net: nn.Module | None = None,
           area_range_px: tuple[float, float] | None = None, threshold: float = 0.5,
           full_extent_mm: float = 360.0, full_size: int = 256, roi_extent_mm: float = 140.0,
           roi_size: int = 192, percentile: tuple[float, float] = (1.0, 99.0),
           top_k: int = 3, max_recentre: int = 4,
           probability: tuple[PhysicalWindow, torch.Tensor] | None = None
           ) -> tuple[tuple[float, float], dict]:
    """Heart centre in source pixels by ``rule`` (see :data:`RULES`), plus diagnostics.

    ``rule="peak"`` with a single detector reproduces ``inference.locate_heart``.
    ``probability`` lets several rules share one detector pass.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    frame, prob = probability if probability is not None else detector_probability(
        image, spacing, crop_nets, full_extent_mm, full_size, percentile)
    components = candidate_components(prob, threshold)
    info: dict = {"n_components": len(components), "fallback": False}
    if not components:
        info["fallback"] = True
        return ((image.shape[-2] - 1) / 2.0, (image.shape[-1] - 1) / 2.0), info

    by_mass = sorted(components, key=lambda c: c.mass, reverse=True)
    if rule == "freq":
        # a one-slice outlier merges with the heart on the stack maximum but not
        # on the per-pixel fraction of slices where the detector fires
        frequency = (prob >= float(threshold)).float().mean(dim=0)
        persistent = candidate_components(frequency[None], 0.5)
        if persistent:
            chosen = max(persistent, key=lambda c: c.mass)
            info["chosen_area_px"] = chosen.area_px
            return window_to_source(frame, *chosen.centre), info
        info["fallback"] = True
        chosen = by_mass[0]
        info["chosen_area_px"] = chosen.area_px
        return window_to_source(frame, *chosen.centre), info
    if rule == "peak":
        chosen = max(components, key=lambda c: c.peak)
    elif rule == "mass":
        chosen = by_mass[0]
    elif rule == "persist":
        chosen = max(components, key=lambda c: c.persistence)
    elif rule == "plausible":
        if area_range_px is None:
            raise ValueError("rule 'plausible' needs area_range_px")
        low, high = area_range_px
        plausible = [c for c in by_mass if low <= c.area_px <= high]
        info["fallback"] = not plausible
        chosen = plausible[0] if plausible else by_mass[0]
    else:
        if myo_net is None:
            raise ValueError(f"rule {rule!r} needs myo_net")
        best = None
        for component in by_mass[:top_k]:
            centre = window_to_source(frame, *component.centre)
            score, myo, window = myocardium_score(image, spacing, centre, myo_net,
                                                  roi_extent_mm, roi_size, percentile)
            if best is None or score > best[0]:
                best = (score, component, myo, window)
        _, chosen, myo, window = best
        info["myo_score"] = best[0]
        if rule in ("myo_recentre", "myo_iter"):
            info["chosen_area_px"] = chosen.area_px
            moved = recentre_on_myocardium(myo, window)
            if moved is None:
                info["fallback"] = True
            else:
                steps = 1
                while rule == "myo_iter" and steps < max_recentre:
                    _, myo, window = myocardium_score(image, spacing, moved, myo_net,
                                                      roi_extent_mm, roi_size, percentile)
                    again = recentre_on_myocardium(myo, window)
                    if again is None:
                        break
                    shift = centre_error_mm(again, moved, spacing)
                    moved, steps = again, steps + 1
                    if shift < 1.0:
                        break
                info["recentre_steps"] = steps
                return moved, info
    info["chosen_area_px"] = chosen.area_px
    return window_to_source(frame, *chosen.centre), info


def centre_error_mm(centre, truth, spacing: Sequence[float]) -> float:
    """Euclidean in-plane distance between two source-pixel points, in millimetres."""
    dy = (float(centre[0]) - float(truth[0])) * float(spacing[0])
    dx = (float(centre[1]) - float(truth[1])) * float(spacing[1])
    return float(np.hypot(dy, dx))
