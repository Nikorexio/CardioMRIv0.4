"""Batched augmentation on the compute device.

A conventional pipeline augments on the host, inside the data loader, one sample
at a time with SciPy/PIL -- which on a GPU run means the accelerator waits for
the CPU.  Everything here is a single batched tensor op:

* the geometric part is one ``affine_grid`` + ``grid_sample`` for the whole batch,
  with the label resampled by the *same* grid in nearest mode, so image and mask
  can never drift apart;
* the intensity part is elementwise arithmetic.

Randomness is split deliberately:

* the *geometric and photometric* draws are a handful of scalars per sample, so
  they are drawn on the host and moved -- a CPU run and a GPU run with the same
  seed then see the same transforms, for the same reason batch order is shared
  (see :mod:`cardiomri_gpu.engine`);
* the *pixel noise field* is drawn on the device.  Drawing it on the host would
  mean copying a full batch-sized tensor over PCIe on every step, which measured
  ~15x slower per epoch than the whole rest of the step.  The consequence is
  stated rather than hidden: with ``noise_sigma > 0`` the noise realisations
  differ between devices, so a strict CPU/GPU numerical comparison should use a
  configuration with augmentation disabled -- which is what ``parity_fixedroi``
  does.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AugmentConfig:
    """Conservative defaults for short-axis cardiac MRI.

    Rotation is unrestricted (the heart has no preferred in-plane orientation),
    scaling is mild, and no vertical/horizontal flip is applied by default:
    flipping a short-axis slice mirrors the ventricles, which is anatomically
    wrong even though it looks harmless.
    """

    probability: float = 0.9
    rotation_degrees: float = 180.0
    scale_range: tuple[float, float] = (0.9, 1.1)
    translate_fraction: float = 0.06
    shear_degrees: float = 5.0
    intensity_scale: tuple[float, float] = (0.9, 1.1)
    intensity_shift: float = 0.05
    gamma_range: tuple[float, float] = (0.8, 1.25)
    noise_sigma: float = 0.01
    flip: bool = False


def _uniform(shape, low: float, high: float, generator: torch.Generator,
             device: torch.device) -> torch.Tensor:
    values = torch.rand(shape, generator=generator) * (high - low) + low
    return values.to(device)


def affine_matrices(batch: int, config: AugmentConfig, generator: torch.Generator,
                    device: torch.device) -> torch.Tensor:
    """``(B, 2, 3)`` matrices for ``F.affine_grid`` in normalised coordinates."""
    radians = _uniform((batch,), -config.rotation_degrees, config.rotation_degrees,
                       generator, device) * torch.pi / 180.0
    scale = _uniform((batch,), *config.scale_range, generator=generator, device=device)
    shear = _uniform((batch,), -config.shear_degrees, config.shear_degrees,
                     generator, device) * torch.pi / 180.0
    shift = _uniform((batch, 2), -config.translate_fraction, config.translate_fraction,
                     generator, device)

    cos, sin = torch.cos(radians), torch.sin(radians)
    # rotation composed with a shear along x, then isotropic scaling
    a = (cos + sin * torch.tan(shear)) / scale
    b = (-sin) / scale
    c = (sin + cos * torch.tan(shear)) / scale
    d = cos / scale
    if config.flip:
        sign = torch.where(torch.rand(batch, generator=generator).to(device) < 0.5, -1.0, 1.0)
        a, c = a * sign, c * sign

    matrix = torch.zeros((batch, 2, 3), device=device, dtype=torch.float32)
    matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2] = a, b, shift[:, 0]
    matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2] = c, d, shift[:, 1]
    return matrix


def augment_batch(image: torch.Tensor, target: torch.Tensor, config: AugmentConfig,
                  generator: torch.Generator, intensity_channels: int = 1,
                  noise_generator: torch.Generator | None = None
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Geometric + intensity augmentation of ``(B, C, H, W)`` and its target.

    ``target`` may be an integer class map ``(B, H, W)`` or a float mask
    ``(B, 1, H, W)``; both ride the same sampling grid in nearest mode.

    ``intensity_channels`` limits photometric augmentation to the leading
    channels.  That matters for ScarSegNet, whose input is
    ``[LGE image, myocardium probability, distance map]``: warping all three
    together is correct, but applying gamma or a brightness shift to a
    probability or a distance would corrupt quantities that are not intensities.

    Samples not selected by ``config.probability`` pass through untouched, so the
    batch keeps its size and the loss stays comparable across steps.
    """
    if image.ndim != 4:
        raise ValueError("expected (B, C, H, W)")
    batch = image.shape[0]
    device = image.device
    if noise_generator is None and config.noise_sigma > 0:
        raise ValueError("noise_sigma > 0 requires a device-side noise_generator")
    selected = (torch.rand(batch, generator=generator).to(device) < config.probability)
    if not bool(selected.any()):
        return image, target

    matrix = affine_matrices(batch, config, generator, device)
    identity = torch.zeros_like(matrix)
    identity[:, 0, 0] = 1.0
    identity[:, 1, 1] = 1.0
    matrix = torch.where(selected.view(-1, 1, 1), matrix, identity)

    grid = F.affine_grid(matrix, list(image.shape), align_corners=False)
    warped = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros",
                           align_corners=False)
    # The label rides the same grid, in nearest mode: no interpolated class ids.
    is_map = target.ndim == 3
    target_in = target.unsqueeze(1).float() if is_map else target.float()
    warped_target = F.grid_sample(target_in, grid, mode="nearest",
                                  padding_mode="zeros", align_corners=False)
    warped_target = warped_target[:, 0].long() if is_map else warped_target.to(target.dtype)

    count = max(1, min(int(intensity_channels), warped.shape[1]))
    channels = warped[:, :count]
    scale = _uniform((batch, 1, 1, 1), *config.intensity_scale, generator=generator,
                     device=device)
    shift = _uniform((batch, 1, 1, 1), -config.intensity_shift, config.intensity_shift,
                     generator, device)
    gamma = _uniform((batch, 1, 1, 1), *config.gamma_range, generator=generator, device=device)
    mask = selected.view(-1, 1, 1, 1)
    intensity = channels.clamp(0.0, 1.0).pow(torch.where(mask, gamma, torch.ones_like(gamma)))
    intensity = intensity * torch.where(mask, scale, torch.ones_like(scale))
    intensity = intensity + torch.where(mask, shift, torch.zeros_like(shift))
    if config.noise_sigma > 0:
        noise = torch.randn(channels.shape, generator=noise_generator,
                            device=device) * config.noise_sigma
        intensity = intensity + torch.where(mask, noise, torch.zeros_like(noise))
    intensity = intensity.clamp(0.0, 1.0)
    if count < warped.shape[1]:
        intensity = torch.cat([intensity, warped[:, count:]], dim=1)
    return intensity, warped_target

def field_of_view_jitter(image: torch.Tensor, target: torch.Tensor,
                         generator: torch.Generator, low: float = 0.35,
                         high: float = 1.0, probability: float = 0.7
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Shrink the content inside the frame to simulate a wider field of view.

    EMIDEC ships tight short-axis crops (~244x138); MyoPS ships whole-chest
    frames (~480x500).  A detector trained only on the former sees the heart at
    one apparent scale and fails on the latter -- measured: mean ROI box IoU 0.38
    on MyoPS against 0.86 on EMIDEC.  Zooming *out* by a random factor and
    zero-padding the rest reproduces that difference at training time without
    touching any target-domain label, so the zero-shot claim survives.

    Implemented as a scaling term inside the same ``affine_grid`` used by
    :func:`augment_batch` -- one extra grid sample for the whole batch.
    """
    batch = image.shape[0]
    device = image.device
    selected = (torch.rand(batch, generator=generator).to(device) < probability)
    zoom = _uniform((batch,), low, high, generator, device)
    zoom = torch.where(selected, zoom, torch.ones_like(zoom))
    # off-centre placement, bounded so the content cannot leave the frame
    room = (1.0 / zoom - 1.0).clamp_min(0.0)
    offset = (torch.rand((batch, 2), generator=generator).to(device) * 2 - 1) * room.unsqueeze(1)

    matrix = torch.zeros((batch, 2, 3), device=device, dtype=torch.float32)
    matrix[:, 0, 0] = 1.0 / zoom
    matrix[:, 1, 1] = 1.0 / zoom
    matrix[:, 0, 2] = offset[:, 0]
    matrix[:, 1, 2] = offset[:, 1]
    grid = F.affine_grid(matrix, list(image.shape), align_corners=False)
    warped = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros",
                           align_corners=False)
    is_map = target.ndim == 3
    target_in = target.unsqueeze(1).float() if is_map else target.float()
    warped_target = F.grid_sample(target_in, grid, mode="nearest", padding_mode="zeros",
                                  align_corners=False)
    warped_target = warped_target[:, 0].long() if is_map else warped_target.to(target.dtype)
    return warped, warped_target
