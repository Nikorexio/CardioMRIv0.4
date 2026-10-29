"""Losses of the Dirichlet / variational model.

Two energy functionals are provided, matching ``cardiomri/losses.py``:

``fibroseg_energy``
    the cascade loss actually used for ScarSegNet --
    ``0.5 Dice + 0.3 WCE + 0.2 Boundary + 0.1 KL(Dir(a)||Dir(1)) + 0.01 R_h``.

``dirichlet_energy``
    the general evidential functional
    ``E = D(a,y) + beta KL + lambda_m R_w(m) + lambda_s R_w(log S)``,
    i.e. the discretised variational problem whose Euler-Lagrange equations are
    the anisotropic-diffusion system solved by :mod:`cardiomri_gpu.pde`.

Numerics: ``digamma``/``lgamma`` and every energy reduction run in fp32 even
inside an autocast region.  Under bf16 the Dirichlet terms lose ~3 significant
digits, which shows up directly in the CPU/GPU comparison, so they are pinned.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .pde import edge_weights
from .regularizers import step_normalized_rh, weighted_dirichlet_energy

Spacing = Sequence[float]


def one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """``(B, H, W) -> (B, K, H, W)`` float one-hot."""
    return F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).to(torch.float32)


def soft_dice_from_probs(probs: torch.Tensor, target: torch.Tensor,
                         eps: float = 1e-6) -> torch.Tensor:
    """Batch-wise soft Dice loss, averaged over classes."""
    probs = probs.float()
    onehot = one_hot(target, probs.shape[1])
    dims = (0, 2, 3)
    intersection = (probs * onehot).sum(dims)
    denominator = (probs + onehot).sum(dims)
    return 1 - ((2 * intersection + eps) / (denominator + eps)).mean()


def expected_log_loss(alpha: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``E_{p~Dir(alpha)}[-log p_y] = digamma(S) - digamma(alpha_y)``."""
    alpha = alpha.float()
    concentration = alpha.sum(1)
    alpha_y = torch.gather(alpha, 1, target.long().unsqueeze(1)).squeeze(1)
    return (torch.digamma(concentration) - torch.digamma(alpha_y)).mean()


def dirichlet_kl_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """``KL( Dir(alpha) || Dir(1) )`` -- the evidential prior term."""
    alpha = alpha.float()
    num_classes = alpha.shape[1]
    beta = torch.ones_like(alpha)
    sum_alpha = alpha.sum(1)
    sum_beta = beta.sum(1)
    log_b_alpha = torch.lgamma(alpha).sum(1) - torch.lgamma(sum_alpha)
    log_b_beta = torch.lgamma(beta).sum(1) - torch.lgamma(sum_beta)
    cross = ((alpha - beta) * (torch.digamma(alpha) - torch.digamma(sum_alpha.unsqueeze(1)))).sum(1)
    del num_classes
    return (log_b_beta - log_b_alpha + cross).mean()


def boundary_gradient_loss(probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable boundary proxy: mismatch of first differences.

    Same engineering approximation as the CPU package -- documented there as a
    proxy for a boundary loss, not a reimplementation of an external one.
    """
    probs = probs.float()
    onehot = one_hot(target, probs.shape[1])
    total = probs.new_zeros(())
    for axis in (2, 3):
        upper = [slice(None)] * 4
        lower = [slice(None)] * 4
        upper[axis] = slice(1, None)
        lower[axis] = slice(None, -1)
        difference = ((probs[tuple(upper)] - probs[tuple(lower)])
                      - (onehot[tuple(upper)] - onehot[tuple(lower)]))
        total = total + difference.abs().mean()
    return total


IGNORE_INDEX = 255          # stage 5d: pixel without a (pseudo-)label


def masked_soft_dice(probs: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                     eps: float = 1e-6) -> torch.Tensor:
    """:func:`soft_dice_from_probs` over the ``valid`` pixels only."""
    probs = probs.float()
    mask = valid.unsqueeze(1).to(torch.float32)
    onehot = one_hot(target, probs.shape[1]) * mask
    probs = probs * mask
    dims = (0, 2, 3)
    intersection = (probs * onehot).sum(dims)
    denominator = (probs + onehot).sum(dims)
    return 1 - ((2 * intersection + eps) / (denominator + eps)).mean()


def masked_weighted_cross_entropy(probs: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                                  class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`weighted_cross_entropy` over the ``valid`` pixels only."""
    log_probs = torch.log(probs.float().clamp_min(1e-8))
    onehot = one_hot(target, log_probs.shape[1])
    picked = (log_probs * onehot).sum(dim=1)
    mask = valid.to(log_probs.dtype)
    if class_weights is None:
        return -(picked * mask).sum() / mask.sum().clamp_min(1.0)
    weights = (class_weights.to(log_probs.dtype).view(1, -1, 1, 1) * onehot).sum(dim=1) * mask
    return -(picked * weights).sum() / weights.sum().clamp_min(1e-12)


def masked_boundary_gradient_loss(probs: torch.Tensor, target: torch.Tensor,
                                  valid: torch.Tensor) -> torch.Tensor:
    """:func:`boundary_gradient_loss` over neighbour pairs whose both pixels are valid."""
    probs = probs.float()
    onehot = one_hot(target, probs.shape[1])
    mask = valid.unsqueeze(1)
    total = probs.new_zeros(())
    for axis in (2, 3):
        upper = [slice(None)] * 4
        lower = [slice(None)] * 4
        upper[axis] = slice(1, None)
        lower[axis] = slice(None, -1)
        difference = ((probs[tuple(upper)] - probs[tuple(lower)])
                      - (onehot[tuple(upper)] - onehot[tuple(lower)]))
        pair = (mask[tuple(upper)] & mask[tuple(lower)]).to(torch.float32)
        count = pair.sum() * probs.shape[1]
        total = total + (difference.abs() * pair).sum() / count.clamp_min(1.0)
    return total


def negative_log_likelihood(log_probs: torch.Tensor, target: torch.Tensor,
                            class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted NLL written as a one-hot contraction.

    Mathematically identical to ``F.nll_loss(..., weight=w)`` with mean reduction
    (``sum_i w_i l_i / sum_i w_i``), but built from a multiply and two sums, both
    of which have deterministic CUDA kernels.  ``nll_loss2d``'s backward does not,
    and it is the only thing that would stop the pipeline from being bit-for-bit
    reproducible run to run.
    """
    log_probs = log_probs.float()
    onehot = one_hot(target, log_probs.shape[1])
    picked = (log_probs * onehot).sum(dim=1)
    if class_weights is None:
        return -picked.mean()
    weights = (class_weights.to(log_probs.dtype).view(1, -1, 1, 1) * onehot).sum(dim=1)
    return -(picked * weights).sum() / weights.sum().clamp_min(1e-12)


def weighted_cross_entropy(probs: torch.Tensor, target: torch.Tensor,
                           class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """NLL on the Dirichlet mean (the model's actual prediction)."""
    return negative_log_likelihood(torch.log(probs.float().clamp_min(1e-8)), target,
                                   class_weights)


def fibroseg_energy(output: dict[str, torch.Tensor], target: torch.Tensor,
                    spacing: Spacing = (1.0, 1.0),
                    class_weights: torch.Tensor | None = None,
                    weights: Sequence[float] = (0.5, 0.3, 0.2, 0.1, 0.01),
                    kl_mode: str = "full", kl_scale: float = 1.0,
                    expected_log_weight: float = 0.0
                    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Cascade loss of ScarSegNet.  Returns ``(total, components)``.

    Pixels labelled ``IGNORE_INDEX`` (stage 5d: pseudo-labels the teacher was not sure of) are left
    out of the Dice, WCE and boundary terms; the KL and R_h terms do not use the label and keep every
    pixel.  A batch without ignored pixels goes through the original code unchanged.
    """
    probs = output["probs"].float()
    alpha = output["alpha"].float()
    if kl_mode != "full" or expected_log_weight > 0:
        # stage 7c: evidential objective of Sensoy et al. (2018) -- KL only on the misleading evidence
        # (target-class evidence removed: alpha_tilde = y + (1 - y) * alpha), scaled by the annealing factor,
        # plus the expected log loss psi(S) - psi(alpha_y), which depends on the Dirichlet strength S.
        if kl_mode not in ("full", "misleading"):
            raise ValueError(f"unknown kl_mode {kl_mode!r}")
        if bool((target == IGNORE_INDEX).any()):
            raise ValueError("kl_mode 'misleading' is not combined with ignored pixels")
        onehot = one_hot(target, alpha.shape[1])
        kl_alpha = onehot + (1 - onehot) * alpha if kl_mode == "misleading" else alpha
        dice = soft_dice_from_probs(probs, target)
        wce = weighted_cross_entropy(probs, target, class_weights)
        boundary = boundary_gradient_loss(probs, target)
        kl = dirichlet_kl_uniform(kl_alpha)
        rh = step_normalized_rh(probs, spacing)
        elog = expected_log_loss(alpha, target) if expected_log_weight > 0 else probs.new_zeros(())
        total = (weights[0] * dice + weights[1] * wce + weights[2] * boundary
                 + weights[3] * float(kl_scale) * kl + weights[4] * rh + float(expected_log_weight) * elog)
        return total, {"dice": dice.detach(), "wce": wce.detach(), "boundary": boundary.detach(),
                       "dirichlet": kl.detach(), "rh": rh.detach(), "expected_log": elog.detach()}
    if bool((target == IGNORE_INDEX).any()):
        valid = target != IGNORE_INDEX
        safe = torch.where(valid, target, torch.zeros_like(target))
        dice = masked_soft_dice(probs, safe, valid)
        wce = masked_weighted_cross_entropy(probs, safe, valid, class_weights)
        boundary = masked_boundary_gradient_loss(probs, safe, valid)
        kl = dirichlet_kl_uniform(alpha)
        rh = step_normalized_rh(probs, spacing)
        total = (weights[0] * dice + weights[1] * wce + weights[2] * boundary
                 + weights[3] * kl + weights[4] * rh)
        return total, {"dice": dice.detach(), "wce": wce.detach(),
                       "boundary": boundary.detach(), "dirichlet": kl.detach(),
                       "rh": rh.detach()}
    dice = soft_dice_from_probs(probs, target)
    wce = weighted_cross_entropy(probs, target, class_weights)
    boundary = boundary_gradient_loss(probs, target)
    kl = dirichlet_kl_uniform(alpha)
    rh = step_normalized_rh(probs, spacing)
    total = (weights[0] * dice + weights[1] * wce + weights[2] * boundary
             + weights[3] * kl + weights[4] * rh)
    return total, {"dice": dice.detach(), "wce": wce.detach(),
                   "boundary": boundary.detach(), "dirichlet": kl.detach(),
                   "rh": rh.detach()}


def false_scar_penalty(probs: torch.Tensor, target: torch.Tensor, top_k: int = 32,
                       scar_from: int = 2,
                       slice_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Penalty for a confident scar spot on a slice that has no scar.

    The voxel-wise terms average over the image, so 20-40 false-positive pixels
    cost almost nothing -- yet one such spot turns a normal patient's scar Dice
    from 1 into 0.  For every slice whose target contains no class >= ``scar_from``
    this term takes the mean of the ``top_k`` largest scar probabilities and
    returns the mean of ``-log(1 - that)`` over those slices (0 if there are none).
    A multiple-instance view: a scar-free slice is a negative bag, and the bag is
    judged by its most scar-like pixels.

    ``slice_mask`` (N,) restricts the penalty further -- e.g. to slices of normal
    patients only, so scar-free slices of pathological hearts are left alone.
    """
    scar = probs[:, scar_from:].float().sum(dim=1).flatten(1)            # (N, H*W)
    negative = ~(target >= scar_from).flatten(1).any(dim=1)             # (N,)
    if slice_mask is not None:
        negative = negative & slice_mask.to(negative.device).bool()
    k = min(int(top_k), scar.shape[1])
    top = scar.topk(k, dim=1).values.mean(dim=1)
    penalty = -torch.log1p(-top.clamp(max=1 - 1e-6))
    weight = negative.to(penalty.dtype)
    return (penalty * weight).sum() / weight.sum().clamp_min(1.0)


def dirichlet_energy(output: dict[str, torch.Tensor], image: torch.Tensor,
                     target: torch.Tensor, spacing: Spacing = (1.0, 1.0),
                     beta_kl: float = 1e-3, lambda_m: float = 1e-2,
                     lambda_s: float = 1e-3, eta: float = 5.0
                     ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """General evidential functional ``E = D + beta KL + l_m R_w(m) + l_s R_w(log S)``."""
    alpha = output["alpha"].float()
    mean = output["probs"].float()
    concentration = output["concentration"].float()
    data = expected_log_loss(alpha, target)
    kl = dirichlet_kl_uniform(alpha)
    weights = edge_weights(image.float(), spacing, eta=eta)
    energy_mean = weighted_dirichlet_energy(mean, weights, spacing)
    energy_scale = weighted_dirichlet_energy(torch.log(concentration), weights, spacing)
    total = data + beta_kl * kl + lambda_m * energy_mean + lambda_s * energy_scale
    return total, {"data": data.detach(), "kl": kl.detach(),
                   "Rm": energy_mean.detach(), "Rs": energy_scale.detach()}


def dice_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                       class_weights: torch.Tensor | None = None,
                       ce_weight: float = 0.55, dice_weight: float = 0.45
                       ) -> torch.Tensor:
    """``0.55 CE + 0.45 Dice`` -- the loss used by the archived CPU run.

    Kept bit-for-bit compatible so that a CPU/GPU training comparison isolates
    the device, not the objective.
    """
    logits = logits.float()
    ce = negative_log_likelihood(F.log_softmax(logits, dim=1), target, class_weights)
    probs = torch.softmax(logits, 1)
    onehot = one_hot(target, logits.shape[1])
    intersection = (probs * onehot).sum((0, 2, 3))
    denominator = (probs + onehot).sum((0, 2, 3))
    dice = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return ce_weight * ce + dice_weight * dice


def dice_cross_entropy_scar_weighted(logits: torch.Tensor, classes: torch.Tensor,
                                     scar_weight: float = 1.0, ce_weight: float = 0.55,
                                     dice_weight: float = 0.45) -> torch.Tensor:
    """MyoSegNet loss with scar pixels up-weighted in the cross-entropy.

    ``classes`` is the full target (0 outside, 1 myocardium, >= 2 scar); the
    network is still trained on myocardium-vs-background (``classes > 0``).  The
    per-pixel CE weight is ``1 + (scar_weight - 1) * [classes >= 2]``, so a bright
    scar that the network would cut out of the myocardium costs more.  With
    ``scar_weight = 1`` this is exactly :func:`dice_cross_entropy`.
    """
    logits = logits.float()
    target = (classes > 0).long()
    log_probs = F.log_softmax(logits, dim=1)
    onehot = one_hot(target, logits.shape[1])
    picked = (log_probs * onehot).sum(dim=1)
    if float(scar_weight) == 1.0:
        ce = -picked.mean()
    else:
        weights = 1.0 + (float(scar_weight) - 1.0) * (classes >= 2).to(picked.dtype)
        ce = -(picked * weights).sum() / weights.sum()
    probs = torch.softmax(logits, 1)
    intersection = (probs * onehot).sum((0, 2, 3))
    denominator = (probs + onehot).sum((0, 2, 3))
    dice = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return ce_weight * ce + dice_weight * dice


def binary_segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``0.5 BCE + 0.5 Dice`` for CropNet."""
    logits = logits.float()
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    intersection = (probs * target).sum(dim=(0, 2, 3))
    denominator = (probs + target).sum(dim=(0, 2, 3))
    dice = 1.0 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return 0.5 * bce + 0.5 * dice


def scar_boundary_ignore(target: torch.Tensor, width: int = 1) -> torch.Tensor:
    """Stage 11c-B: the target with pixels within ``width`` px (Chebyshev) of the scar boundary set to ``IGNORE_INDEX``.

    The band lies on both sides of the boundary (scar / myocardium and scar / blood or background), so the network is not
    penalised for placing the contour anywhere inside it.  Pixels already ignored stay ignored.
    """
    if width <= 0:
        return target
    known = target != IGNORE_INDEX
    scar = ((target >= 2) & known).float().unsqueeze(1)
    k = 2 * int(width) + 1
    dilated = F.max_pool2d(scar, k, stride=1, padding=int(width))
    eroded = -F.max_pool2d(-scar, k, stride=1, padding=int(width))
    band = (dilated > 0.5) & (eroded < 0.5)
    out = target.clone()
    out[band.squeeze(1) & known] = IGNORE_INDEX
    return out


def transmural_ray_loss(probs: torch.Tensor, target: torch.Tensor, n_angles: int = 72, n_radii: int = 80,
                        min_myo_pixels: int = 20) -> torch.Tensor:
    """Stage 11c-T: mean |t_pred - t_GT| of the scar fraction of the wall along rays from the myocardium centroid.

    Per slice the centre is the centroid of the ground-truth myocardium (classes >= 1); ``n_angles`` rays of ``n_radii``
    samples spaced 1 px are read bilinearly.  On a ray t_GT = sum(m s) / sum(m) and t_pred = sum(m p) / sum(m), with m the
    ground-truth myocardium, s the ground-truth scar and p the predicted scar probability (classes >= 2).  Rays crossing
    fewer than two myocardium samples and slices with fewer than ``min_myo_pixels`` myocardium pixels are left out.
    """
    known = target != IGNORE_INDEX
    myo = ((target >= 1) & known).float()
    scar = ((target >= 2) & known).float()
    p = probs[:, 2:].float().sum(dim=1)
    n, h, w = myo.shape
    count = myo.flatten(1).sum(dim=1)
    use = count >= min_myo_pixels
    if not bool(use.any()):
        return probs.new_zeros(())
    myo, scar, p, count = myo[use], scar[use], p[use], count[use]
    ys = torch.arange(h, device=myo.device, dtype=torch.float32).view(1, h, 1)
    xs = torch.arange(w, device=myo.device, dtype=torch.float32).view(1, 1, w)
    cy = (myo * ys).flatten(1).sum(dim=1) / count
    cx = (myo * xs).flatten(1).sum(dim=1) / count
    theta = torch.arange(n_angles, device=myo.device, dtype=torch.float32) * (2 * torch.pi / n_angles)
    radius = torch.arange(n_radii, device=myo.device, dtype=torch.float32)
    gx = cx.view(-1, 1, 1) + radius.view(1, 1, -1) * torch.cos(theta).view(1, -1, 1)
    gy = cy.view(-1, 1, 1) + radius.view(1, 1, -1) * torch.sin(theta).view(1, -1, 1)
    grid = torch.stack([2 * gx / (w - 1) - 1, 2 * gy / (h - 1) - 1], dim=-1)          # (n, A, R, 2)
    fields = torch.stack([myo, scar, p], dim=1)                                          # (n, 3, H, W)
    rays = F.grid_sample(fields, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    m, s, q = rays[:, 0], rays[:, 1], rays[:, 2]
    wall = m.sum(dim=-1)
    valid = wall >= 2
    if not bool(valid.any()):
        return probs.new_zeros(())
    t_gt = (m * s).sum(dim=-1) / wall.clamp_min(1e-6)
    t_pred = (m * q).sum(dim=-1) / wall.clamp_min(1e-6)
    return (t_pred - t_gt).abs()[valid].mean()


# --------------------------------------------------------------------------- #
# stage 11e: Dirichlet with soft targets at the scar contour
# --------------------------------------------------------------------------- #

def soft_scar_target(target: torch.Tensor, sigma: float = 1.0, num_classes: int = 3) -> torch.Tensor:
    """``(B, H, W)`` hard labels -> ``(B, K, H, W)`` soft target with an uncertain scar contour.

    Inside the GT myocardium (classes >= 1) the scar share is ``t = Phi(-d / sigma)``, ``d`` the signed distance (px) of the
    pixel centre to the scar contour (contour half a pixel outside the outermost scar pixel; ``d < 0`` inside the scar):
    a contour position known up to an SD of ``sigma`` pixels.  ``t < 0.01 -> 0``, ``t > 0.99 -> 1``.  Myocardium = ``1 - t``
    inside the myocardium; the outside class stays hard.
    """
    from .edt import edt
    target = target.long()
    myo = target >= 1
    scar = target == 2
    d_in = edt(scar.float(), (1.0, 1.0))
    d_out = edt((~scar).float(), (1.0, 1.0))
    d = torch.where(scar, 0.5 - d_in, d_out - 0.5)
    t = 0.5 * torch.erfc(d / (float(sigma) * 2.0 ** 0.5))
    t = torch.where(t < 0.01, torch.zeros_like(t), torch.where(t > 0.99, torch.ones_like(t), t)) * myo.float()
    out = torch.zeros((target.shape[0], num_classes, *target.shape[1:]), device=target.device, dtype=torch.float32)
    out[:, 0] = (~myo).float()
    out[:, 1] = myo.float() - t
    out[:, 2] = t
    return out


def _boundary_mismatch(probs: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """:func:`boundary_gradient_loss` against an arbitrary (soft) reference ``(B, K, H, W)``."""
    total = probs.new_zeros(())
    for axis in (2, 3):
        upper = [slice(None)] * 4
        lower = [slice(None)] * 4
        upper[axis] = slice(1, None)
        lower[axis] = slice(None, -1)
        difference = ((probs[tuple(upper)] - probs[tuple(lower)])
                      - (reference[tuple(upper)] - reference[tuple(lower)]))
        total = total + difference.abs().mean()
    return total


def fibroseg_energy_soft(output: dict[str, torch.Tensor], target: torch.Tensor, sigma: float = 1.0,
                         spacing: Spacing = (1.0, 1.0), class_weights: torch.Tensor | None = None,
                         weights: Sequence[float] = (0.5, 0.3, 0.2, 0.1, 0.01), kl_scale: float = 1.0,
                         expected_log_weight: float = 0.3) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage 11e (``dsoft``): the stage-7c evidential objective with the soft contour target of :func:`soft_scar_target`.

    Dice, weighted CE and the boundary proxy use the soft target ``T``; the KL to ``Dir(1)`` acts on the evidence the
    target does not support, ``alpha~_k = 1 + (1 - T_k)(alpha_k - 1)`` (equal to stage 7c for a one-hot ``T``); the
    expected log loss is ``sum_k T_k (psi(S) - psi(alpha_k))``.  As ``sigma -> 0`` this is exactly the 7c objective.
    """
    probs = output["probs"].float()
    alpha = output["alpha"].float()
    soft = soft_scar_target(target, sigma, probs.shape[1])
    dims = (0, 2, 3)
    dice = 1 - ((2 * (probs * soft).sum(dims) + 1e-6) / ((probs + soft).sum(dims) + 1e-6)).mean()
    w = (class_weights.to(probs.dtype).view(1, -1, 1, 1) if class_weights is not None
         else torch.ones((1, probs.shape[1], 1, 1), device=probs.device))
    weighted = w * soft
    wce = -(weighted * torch.log(probs.clamp_min(1e-8))).sum() / weighted.sum().clamp_min(1e-12)
    boundary = _boundary_mismatch(probs, soft)
    kl = dirichlet_kl_uniform(1.0 + (1.0 - soft) * (alpha - 1.0))
    concentration = alpha.sum(1, keepdim=True)
    elog = (soft * (torch.digamma(concentration) - torch.digamma(alpha))).sum(1).mean()
    rh = step_normalized_rh(probs, spacing)
    total = (weights[0] * dice + weights[1] * wce + weights[2] * boundary
             + weights[3] * float(kl_scale) * kl + weights[4] * rh + float(expected_log_weight) * elog)
    return total, {"dice": dice.detach(), "wce": wce.detach(), "boundary": boundary.detach(),
                   "dirichlet": kl.detach(), "rh": rh.detach(), "expected_log": elog.detach()}
