"""Physical-space resampling: one common grid for cohorts acquired differently.

Why this module exists
----------------------
``scripts/domain_gap.py`` measured what actually separates EMIDEC from MyoPS, and
the answer is narrow:

===========================  ==========  ==========  ======
quantity                     EMIDEC      MyoPS       ratio
===========================  ==========  ==========  ======
in-plane spacing, mm/px      1.4583      0.7291      0.50
heart width, **mm**          73.0        72.9        1.00
heart width, **px**          49          99          2.02
frame field of view, mm      350 x 353   353 x 351   ~1.0
frame aspect ratio           0.46 .. 2.19  0.98 .. 1.04  --
===========================  ==========  ==========  ======

The hearts are the same physical size and the frames cover the same physical
area.  What differs is the **sampling**: MyoPS is acquired at exactly half the
pixel pitch, so the same organ occupies twice the pixels.  On top of that,
EMIDEC frames have wildly varying aspect ratios, and the old pipeline squashed
every crop onto a square pixel grid -- an anisotropic distortion of up to 2.2x
for EMIDEC and almost none for MyoPS.

Both are geometry problems with an exact geometric fix: stop working in pixels
and start working in millimetres.  A fixed **physical** window, sampled onto a
fixed pixel grid, puts the heart at the same scale and the same aspect in every
cohort.

Information loss
----------------
The target pitch is chosen as the *finer* of the two cohorts (0.729 mm/px) for
the segmentation ROI, so MyoPS is resampled at its native resolution and EMIDEC
is upsampled: no cohort is decimated, and nothing is cropped away that the old
pipeline kept.  The detector runs on a coarser common grid (1.458 mm/px, EMIDEC
native) because localisation does not need fine detail -- that is the only place
where one cohort is downsampled, and it is a deliberate trade against compute.

All mappings here are affine and exact; ``align_corners=True`` is used so pixel
centres map to pixel centres with no half-pixel fudge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PhysicalWindow:
    """A square physical window on one case.

    ``centre`` is in source pixel coordinates ``(y, x)``, ``extent_mm`` is the
    side of the window in millimetres and ``size`` the side of the output grid.
    """

    centre_y: float
    centre_x: float
    extent_mm: float
    size: int
    spacing_y: float
    spacing_x: float

    @property
    def pitch_mm(self) -> float:
        """Millimetres per pixel of the resampled grid."""
        return float(self.extent_mm) / float(self.size)

    def scale(self) -> tuple[float, float]:
        """Source pixels per output pixel, per axis."""
        return (self.pitch_mm / float(self.spacing_y), self.pitch_mm / float(self.spacing_x))

    def to_dict(self) -> dict[str, float]:
        return {"centre_y": self.centre_y, "centre_x": self.centre_x,
                "extent_mm": self.extent_mm, "size": self.size,
                "pitch_mm": self.pitch_mm,
                "spacing_y": self.spacing_y, "spacing_x": self.spacing_x}


def _normalise(coordinate: torch.Tensor, length: int) -> torch.Tensor:
    """Pixel index -> ``[-1, 1]`` with ``align_corners=True`` semantics."""
    return coordinate * (2.0 / max(length - 1, 1)) - 1.0


def sampling_grid(window: PhysicalWindow, shape: Sequence[int],
                  device: torch.device) -> torch.Tensor:
    """Grid mapping the output window onto the source image, ``(1, S, S, 2)``."""
    height, width = int(shape[0]), int(shape[1])
    scale_y, scale_x = window.scale()
    index = torch.arange(window.size, device=device, dtype=torch.float32)
    centred = index - (window.size - 1) / 2.0
    source_y = window.centre_y + centred * scale_y
    source_x = window.centre_x + centred * scale_x
    grid_y = _normalise(source_y, height).view(-1, 1).expand(window.size, window.size)
    grid_x = _normalise(source_x, width).view(1, -1).expand(window.size, window.size)
    return torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)


def inverse_grid(window: PhysicalWindow, shape: Sequence[int],
                 device: torch.device) -> torch.Tensor:
    """Grid mapping the source image back onto the window, ``(1, H, W, 2)``.

    Used to put a prediction made on the common grid back into the original
    image geometry, where the ground truth lives and the metrics are defined.
    """
    height, width = int(shape[0]), int(shape[1])
    scale_y, scale_x = window.scale()
    ys = torch.arange(height, device=device, dtype=torch.float32)
    xs = torch.arange(width, device=device, dtype=torch.float32)
    window_y = (ys - window.centre_y) / scale_y + (window.size - 1) / 2.0
    window_x = (xs - window.centre_x) / scale_x + (window.size - 1) / 2.0
    grid_y = _normalise(window_y, window.size).view(-1, 1).expand(height, width)
    grid_x = _normalise(window_x, window.size).view(1, -1).expand(height, width)
    return torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)


def resample(volume: torch.Tensor, window: PhysicalWindow, nearest: bool = False
             ) -> torch.Tensor:
    """Resample ``(S, H, W)`` or ``(S, C, H, W)`` onto the physical window."""
    squeeze = volume.ndim == 3
    batch = volume.unsqueeze(1) if squeeze else volume
    grid = sampling_grid(window, batch.shape[-2:], batch.device)
    grid = grid.expand(batch.shape[0], -1, -1, -1)
    out = F.grid_sample(batch.float(), grid, mode="nearest" if nearest else "bilinear",
                        padding_mode="zeros", align_corners=True)
    return out[:, 0] if squeeze else out


def restore(values: torch.Tensor, window: PhysicalWindow, shape: Sequence[int],
            nearest: bool = False) -> torch.Tensor:
    """Inverse of :func:`resample`: window grid -> original image geometry."""
    squeeze = values.ndim == 3
    batch = values.unsqueeze(1) if squeeze else values
    grid = inverse_grid(window, shape, batch.device)
    grid = grid.expand(batch.shape[0], -1, -1, -1)
    out = F.grid_sample(batch.float(), grid, mode="nearest" if nearest else "bilinear",
                        padding_mode="zeros", align_corners=True)
    return out[:, 0] if squeeze else out


def frame_window(shape: Sequence[int], spacing: Sequence[float], extent_mm: float,
                 size: int) -> PhysicalWindow:
    """Window covering a fixed physical extent centred on the frame."""
    height, width = int(shape[0]), int(shape[1])
    return PhysicalWindow((height - 1) / 2.0, (width - 1) / 2.0, float(extent_mm), int(size),
                          float(spacing[0]), float(spacing[1]))


def centred_window(centre_y: float, centre_x: float, spacing: Sequence[float],
                   extent_mm: float, size: int) -> PhysicalWindow:
    """Window of a fixed physical size centred on a point.

    The ROI is a fixed *physical* square rather than a fitted bounding box: the
    heart is 73 mm wide in both cohorts, so a fixed window makes the organ occupy
    the same pixels everywhere, which a fitted box -- rescaled to a constant pixel
    grid -- explicitly does not.
    """
    return PhysicalWindow(float(centre_y), float(centre_x), float(extent_mm), int(size),
                          float(spacing[0]), float(spacing[1]))


def window_to_source(window: PhysicalWindow, y: float, x: float) -> tuple[float, float]:
    """Map a point from window pixel coordinates back to source pixel coordinates."""
    scale_y, scale_x = window.scale()
    half = (window.size - 1) / 2.0
    return (window.centre_y + (float(y) - half) * scale_y,
            window.centre_x + (float(x) - half) * scale_x)


def mask_centre(mask: torch.Tensor) -> tuple[float, float]:
    """Centre of the bounding box of a 2-D mask, in pixel coordinates."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if xs.numel() == 0:
        return (mask.shape[0] - 1) / 2.0, (mask.shape[1] - 1) / 2.0
    return (float(ys.min() + ys.max()) / 2.0, float(xs.min() + xs.max()) / 2.0)
