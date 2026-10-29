"""Variational regularisers, batched and spacing-aware.

Formulas are taken verbatim from ``cardiomri/regularizers.py`` (v0.3.1.post1);
the differences are implementation-level only:

* the per-axis Python ``sum(list)`` is replaced by an in-place accumulation, so
  the autograd graph holds one node per axis instead of a chain of temporaries;
* every reduction is written so that an entire batch is handled by one kernel;
* the reductions are forced to fp32 even under autocast, because the Dirichlet
  energies involve differences of large nearly-equal numbers.

Equivalence with the CPU implementation is asserted in ``tests/test_parity.py``.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .pde import edge_weights, forward_difference, spatial_gradients

Spacing = Sequence[float]


def step_normalized_rh(prob: torch.Tensor, spacing: Spacing = (1.0, 1.0),
                       reduction: str = "mean") -> torch.Tensor:
    """Physically normalised quadratic energy ``R_h``.

    ``sum_j mean_b,x [ sum_k ( (p_k[x+e_j] - p_k[x]) / h_j )^2 ]`` -- the discrete
    Dirichlet energy of the probability field on the *physical* grid.
    """
    ndim_spatial = len(spacing)
    total = prob.new_zeros(())
    for j, h in enumerate(spacing):
        axis = prob.ndim - ndim_spatial + j
        difference = forward_difference(prob, axis, h)
        total = total + difference.pow(2).sum(dim=1).mean()
    return total if reduction == "mean" else total * prob.shape[0]


def total_variation(prob: torch.Tensor, mode: str = "l2") -> torch.Tensor:
    """Isotropic-grid TV (``l1``) or squared-gradient (``l2``) penalty."""
    total = prob.new_zeros(())
    for axis in range(2, prob.ndim):
        difference = forward_difference(prob, axis, 1.0)
        total = total + (difference.abs().mean() if mode == "l1"
                         else difference.pow(2).sum(dim=1).mean())
    return total


def weighted_dirichlet_energy(field: torch.Tensor, weights: Sequence[torch.Tensor],
                              spacing: Spacing = (1.0, 1.0)) -> torch.Tensor:
    """``sum_j mean[ w_j * |D_h_j f|^2 ]`` -- the energy whose stationary point
    solves ``div(w grad f) = 0``."""
    total = field.new_zeros(())
    for weight, gradient in zip(weights, spatial_gradients(field, spacing)):
        total = total + (weight * gradient.pow(2).sum(dim=1, keepdim=True)).mean()
    return total


def anisotropic_energy(field: torch.Tensor, image: torch.Tensor,
                       spacing: Spacing = (1.0, 1.0), eta: float = 5.0,
                       eps: float = 1e-3) -> torch.Tensor:
    """Convenience wrapper: build Perona-Malik weights from ``image`` and apply
    :func:`weighted_dirichlet_energy` to ``field``."""
    return weighted_dirichlet_energy(field, edge_weights(image, spacing, eta, eps), spacing)


def curvature_energy(field: torch.Tensor, spacing: Spacing = (1.0, 1.0),
                     eps: float = 1e-6) -> torch.Tensor:
    """Mean-curvature (TV-flow) energy ``mean |grad f|`` on the physical grid.

    Its gradient flow is ``df/dt = div(grad f / |grad f|)``, the curvature-motion
    PDE.  Used as an optional shape prior; disabled by default.
    """
    squared = None
    for gradient in spatial_gradients(field, spacing):
        # align shapes by cropping the trailing element of the other axes
        trimmed = gradient
        for other in range(len(spacing)):
            axis = field.ndim - len(spacing) + other
            if trimmed.shape[axis] != field.shape[axis] - 1:
                index = [slice(None)] * field.ndim
                index[axis] = slice(None, -1)
                trimmed = trimmed[tuple(index)]
        squared = trimmed.pow(2) if squared is None else squared + trimmed.pow(2)
    if squared is None:
        raise ValueError("empty spacing")
    return squared.add(eps).sqrt().sum(dim=1).mean()
