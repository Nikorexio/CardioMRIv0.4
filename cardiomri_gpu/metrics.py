"""Segmentation metrics, batched on the device.

The CPU package evaluates one patient at a time with NumPy/SciPy; on the archived
run the evaluation of 20 EMIDEC + 25 MyoPS patients took longer than the training
itself, because every HD95 builds two SciPy distance transforms.

Here Dice/AVD are pure reductions and HD95 reuses :mod:`cardiomri_gpu.edt`, so a
whole patient volume (or a whole batch of them) is one sequence of kernels.

Conventions are kept identical to the archived CPU run so the numbers are
comparable:

* ``dice`` returns 1.0 when both masks are empty;
* ``hd95`` uses the *image-diagonal penalty* when exactly one mask is empty
  (``cpu_fixedroi.hd95_with_empty_diagonal``), not ``inf``;
* ``avd`` is the absolute difference of voxel counts.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .edt import edt, surface


def dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """Dice coefficient of two boolean volumes."""
    p = pred.bool()
    t = target.bool()
    if not bool(p.any()) and not bool(t.any()):
        return 1.0
    intersection = (p & t).sum().double()
    return float((2 * intersection + eps) / (p.sum().double() + t.sum().double() + eps))


def absolute_volume_difference(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(abs(int(pred.bool().sum()) - int(target.bool().sum())))


def hd95(pred: torch.Tensor, target: torch.Tensor,
         spacing: Sequence[float] | None = None) -> float:
    """95th-percentile symmetric Hausdorff distance, in millimetres."""
    p = pred.bool()
    t = target.bool()
    ndim = p.ndim
    spacing = tuple(float(s) for s in (spacing if spacing is not None else (1.0,) * ndim))
    empty_p, empty_t = not bool(p.any()), not bool(t.any())
    if empty_p and empty_t:
        return 0.0
    if empty_p or empty_t:
        extent = torch.tensor([s * n for s, n in zip(spacing, p.shape)], dtype=torch.float64)
        return float(extent.pow(2).sum().sqrt())
    surface_p = surface(p, ndim)
    surface_t = surface(t, ndim)
    distance_to_t = edt(~surface_t, spacing)[surface_p]
    distance_to_p = edt(~surface_p, spacing)[surface_t]
    both = torch.cat([distance_to_t, distance_to_p]).double()
    return float(torch.quantile(both, 0.95))


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """AUROC via the rank (Mann-Whitney U) identity, with tie correction."""
    scores = scores.reshape(-1).double()
    labels = labels.reshape(-1).double()
    positives = labels.sum()
    negatives = labels.numel() - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = torch.argsort(scores)
    sorted_scores = scores[order]
    ranks = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float64)
    # average ranks inside groups of equal scores
    unique, inverse, counts = torch.unique(sorted_scores, return_inverse=True, return_counts=True)
    rank_sum = torch.zeros(unique.numel(), device=scores.device, dtype=torch.float64)
    rank_sum.index_add_(0, inverse, ranks)
    average = (rank_sum / counts)[inverse]
    positive_ranks = average[labels[order] > 0].sum()
    return float((positive_ranks - positives * (positives + 1) / 2) / (positives * negatives))


def uncertainty_error_auc(uncertainty: torch.Tensor, pred: torch.Tensor,
                          target: torch.Tensor) -> float:
    """AUROC of uncertainty as a detector of voxel-wise errors."""
    error = (pred.reshape(-1) != target.reshape(-1)).double()
    return roc_auc(uncertainty.reshape(-1), error)


def expected_calibration_error(probs: torch.Tensor, target: torch.Tensor,
                               bins: int = 15) -> float:
    """ECE of a ``(K, ...)`` probability map against an integer target."""
    flat = probs.reshape(probs.shape[0], -1).t()          # (N, K)
    confidence, prediction = flat.max(dim=1)
    correct = (prediction == target.reshape(-1)).double()
    edges = torch.linspace(0, 1, bins + 1, device=probs.device, dtype=confidence.dtype)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selector = (confidence > lower) & (confidence <= upper)
        if lower == 0:
            selector |= confidence == 0
        if not bool(selector.any()):
            continue
        weight = float(selector.double().mean())
        total += weight * abs(float(correct[selector].mean()) - float(confidence[selector].mean()))
    return total


def dice_batch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample Dice for ``(N, ...)`` boolean tensors -- one kernel, no loop."""
    dims = tuple(range(1, pred.ndim))
    p = pred.bool()
    t = target.bool()
    intersection = (p & t).sum(dims).double()
    total = p.sum(dims).double() + t.sum(dims).double()
    value = (2 * intersection + eps) / (total + eps)
    return torch.where(total == 0, torch.ones_like(value), value)


def dice_over_thresholds(probability: torch.Tensor, target: torch.Tensor,
                         thresholds: torch.Tensor) -> torch.Tensor:
    """Dice of ``probability >= t`` for every ``t``, computed in one pass.

    Returns ``(T,)``.  The CPU pipeline sweeps thresholds with a Python loop over
    patients inside a loop over thresholds; this evaluates the full grid as a
    single broadcast reduction.
    """
    flat_probability = probability.reshape(1, -1)
    flat_target = target.reshape(1, -1).bool()
    predicted = flat_probability >= thresholds.reshape(-1, 1)
    intersection = (predicted & flat_target).sum(dim=1).double()
    total = predicted.sum(dim=1).double() + flat_target.sum().double()
    value = (2 * intersection + 1e-8) / (total + 1e-8)
    return torch.where(total == 0, torch.ones_like(value), value)


def bootstrap_mean_ci(values: torch.Tensor, samples: int = 10_000, seed: int = 2026,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Percentile bootstrap of the mean, drawn on the device.

    ``B x n`` index draws in one kernel instead of a Python loop -- the archived
    CPU run spent minutes here.
    """
    values = values.reshape(-1).double()
    n = values.numel()
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    generator = torch.Generator(device=values.device)
    generator.manual_seed(int(seed))
    index = torch.randint(0, n, (samples, n), generator=generator, device=values.device)
    means = values[index].mean(dim=1)
    low = float(torch.quantile(means, alpha / 2))
    high = float(torch.quantile(means, 1 - alpha / 2))
    return float(values.mean()), low, high
