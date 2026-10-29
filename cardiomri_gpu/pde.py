"""Discrete differential operators and the anisotropic-diffusion PDE layer.

The model this pipeline trains is a *variational* one.  Its regularisers are
discretisations of

    R_w(f) = sum_j  integral  w_j(x) |df/dx_j|^2 dx ,     w_j = exp(-eta |dI/dx_j|^2) + eps

whose Euler-Lagrange equation is the anisotropic-diffusion (Perona-Malik) PDE

    div( w grad f ) = 0 ,      gradient flow:   df/dt = div( w grad f ).

``diffuse`` integrates that flow explicitly; ``AnisotropicDiffusion`` wraps it as
a differentiable layer so the PDE can be unrolled inside the network (training)
or used as an edge-preserving refinement (inference).

Every operator is spacing-aware: finite differences are divided by the physical
step ``h`` in millimetres, which is what ``cardiomri/regularizers.py`` does and
what makes the energies comparable across resampled ROIs.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

Spacing = Sequence[float]


def forward_difference(field: torch.Tensor, axis: int, step: float = 1.0) -> torch.Tensor:
    """``(f[i+1] - f[i]) / h`` along ``axis``; the result is one element shorter."""
    upper = [slice(None)] * field.ndim
    lower = [slice(None)] * field.ndim
    upper[axis] = slice(1, None)
    lower[axis] = slice(None, -1)
    return (field[tuple(upper)] - field[tuple(lower)]) / float(step)


def spatial_gradients(field: torch.Tensor, spacing: Spacing = (1.0, 1.0)) -> list[torch.Tensor]:
    """Forward differences along the trailing ``len(spacing)`` axes."""
    ndim_spatial = len(spacing)
    return [forward_difference(field, field.ndim - ndim_spatial + j, h)
            for j, h in enumerate(spacing)]


def divergence(fluxes: Sequence[torch.Tensor], reference: torch.Tensor,
               spacing: Spacing = (1.0, 1.0)) -> torch.Tensor:
    """Backward difference adjoint of :func:`spatial_gradients`.

    ``fluxes[j]`` lives on the staggered grid between neighbours along axis ``j``
    (shape shortened by one there).  Zero-flux (Neumann) boundaries are used, so
    the discrete pair (grad, -div) is exactly adjoint and the diffusion below is
    mass-conserving.
    """
    ndim_spatial = len(spacing)
    out = torch.zeros_like(reference)
    for j, h in enumerate(spacing):
        axis = reference.ndim - ndim_spatial + j
        padding = [0] * (2 * reference.ndim)
        # pad one zero at the "low" side, then at the "high" side, and subtract
        pad_axis = reference.ndim - 1 - axis
        low = list(padding)
        low[2 * pad_axis] = 1
        high = list(padding)
        high[2 * pad_axis + 1] = 1
        flux = fluxes[j]
        out = out + (torch.nn.functional.pad(flux, high)
                     - torch.nn.functional.pad(flux, low)) / float(h)
    return out


def edge_weights(image: torch.Tensor, spacing: Spacing = (1.0, 1.0),
                 eta: float | torch.Tensor = 5.0,
                 eps: float = 1e-3) -> list[torch.Tensor]:
    """Perona-Malik edge weights ``exp(-eta |D_h I|^2) + eps`` per direction.

    Identical formula to ``cardiomri.regularizers.edge_weights``; the channel sum
    keeps a singleton channel axis so the weights broadcast over class channels.
    """
    weights = []
    for gradient in spatial_gradients(image, spacing):
        magnitude = gradient.pow(2).sum(dim=1, keepdim=True)
        weights.append(torch.exp(-eta * magnitude) + float(eps))
    return weights


def diffusion_step(field: torch.Tensor, weights: Sequence[torch.Tensor],
                   spacing: Spacing = (1.0, 1.0),
                   dt: float | torch.Tensor = 0.1) -> torch.Tensor:
    """One explicit Euler step of ``df/dt = div(w grad f)``.

    ``dt`` may be a 0-dim tensor, in which case it stays on the device and keeps
    its gradient -- no ``.item()``, no host synchronisation inside the loop.
    """
    fluxes = [w * g for w, g in zip(weights, spatial_gradients(field, spacing))]
    scale = dt if isinstance(dt, torch.Tensor) else float(dt)
    return field + scale * divergence(fluxes, field, spacing)


def stable_dt(weights: Sequence[torch.Tensor], spacing: Spacing,
              safety: float = 0.9) -> torch.Tensor:
    """Largest explicit time step satisfying the CFL condition.

    For ``df/dt = div(w grad f)`` an explicit scheme is stable while
    ``dt <= 1 / (2 * sum_j w_max / h_j^2)``.  The bound is returned as a 0-dim
    device tensor: reading it as a Python float would synchronise the stream.
    """
    total = None
    for w, h in zip(weights, spacing):
        term = w.detach().amax() / (float(h) ** 2)
        total = term if total is None else total + term
    if total is None:
        raise ValueError("no diffusion weights supplied")
    return float(safety) / (2.0 * total.clamp_min(1e-12))


def diffuse(field: torch.Tensor, image: torch.Tensor, spacing: Spacing = (1.0, 1.0),
            steps: int = 5, eta: float = 5.0, eps: float = 1e-3,
            dt: float | torch.Tensor | None = None,
            renormalize: bool = False) -> torch.Tensor:
    """Integrate the edge-preserving diffusion flow for ``steps`` explicit steps.

    ``dt=None`` picks the CFL-stable step automatically.  With
    ``renormalize=True`` the field is re-projected onto the probability simplex
    after every step, which keeps a diffused class-probability map a valid
    probability map.
    """
    weights = edge_weights(image, spacing, eta=eta, eps=eps)
    step_size = stable_dt(weights, spacing) if dt is None else dt
    out = field
    for _ in range(int(steps)):
        out = diffusion_step(out, weights, spacing, step_size)
        if renormalize:
            out = out.clamp_min(1e-8)
            out = out / out.sum(dim=1, keepdim=True)
    return out


class AnisotropicDiffusion(nn.Module):
    """Differentiable unrolled diffusion layer.

    Placed after the Dirichlet head it acts as a *learned* PDE solver: the step
    count is fixed, the diffusivity scale ``eta`` and the flow time are trainable,
    and gradients flow through every explicit step.  All of it is elementwise
    stencil arithmetic, i.e. perfectly parallel on the GPU.
    """

    def __init__(self, steps: int = 5, eta: float = 5.0, eps: float = 1e-3,
                 learn_eta: bool = True, learn_time: bool = True,
                 renormalize: bool = True) -> None:
        super().__init__()
        self.steps = int(steps)
        self.eps = float(eps)
        self.renormalize = bool(renormalize)
        log_eta = torch.tensor(float(eta)).log()
        self.log_eta = nn.Parameter(log_eta, requires_grad=bool(learn_eta))
        # Flow time is parameterised in units of the CFL-stable step, so the
        # scheme cannot leave its stability region whatever the optimiser does.
        self.rate = nn.Parameter(torch.tensor(0.9), requires_grad=bool(learn_time))

    def forward(self, field: torch.Tensor, image: torch.Tensor,
                spacing: Spacing = (1.0, 1.0)) -> torch.Tensor:
        if self.steps <= 0:
            return field
        weights = edge_weights(image, spacing, eta=self.log_eta.exp(), eps=self.eps)
        cfl = stable_dt(weights, spacing, safety=1.0)
        dt = self.rate.clamp(0.0, 0.99) * cfl
        out = field
        for _ in range(self.steps):
            out = diffusion_step(out, weights, spacing, dt)
            if self.renormalize:
                out = out.clamp_min(1e-8)
                out = out / out.sum(dim=1, keepdim=True)
        return out

    def extra_repr(self) -> str:
        return f"steps={self.steps}, eta={float(self.log_eta.exp()):.3f}, eps={self.eps}"
