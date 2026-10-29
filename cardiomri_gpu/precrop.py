"""Pre-crop simulation for the heart detector (v0.4, PLAN stage 2, decision P3).

CMR-MULTI ships images already cropped around the heart (field of view 97-252 mm).  At inference
the 360-mm detector frame is centred on the image centre, so such an input is a small patch of
anatomy, centred on the heart, surrounded by zeros (frame coverage 0.13 against 0.77-0.95 for the
full-field sets; JOURNAL 2026-10-16, stage 1).  A detector trained on full fields never saw that.

:class:`PreCrop` turns a batch of full-field detector frames into such inputs:

1. a random rectangle of ``size_mm`` (width and height drawn independently) that contains the
   slice's heart is cut out of the part of the frame that holds image data;
2. intensities are re-scaled inside the rectangle (1-99 percentiles over its pixels), everything
   outside becomes 0 -- the v0.4 preprocessing of a real pre-cropped image (pad mode ``masked``);
3. the rectangle is moved to the frame centre, as ``frame_window`` would place a real crop.

Everything is one batched op (coordinate masks, ``nanquantile``, one ``grid_sample`` with an
integer translation, which is exact under bilinear sampling).  Random draws come from a seeded
CPU generator, like the rest of the augmentation.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PreCrop:
    """``allowed`` (N,) bool: slices of full-field sets; ``image_box`` (N, 4) float
    ``(y0, y1, x0, x1)``: the frame pixels that hold image data (end-exclusive)."""

    allowed: torch.Tensor
    image_box: torch.Tensor
    pitch_mm: float
    generator: torch.Generator
    probability: float = 0.5
    size_mm: tuple[float, float] = (95.0, 260.0)
    margin_px: float = 4.0
    percentile: tuple[float, float] = (1.0, 99.0)

    def __call__(self, x: torch.Tensor, y: torch.Tensor, index: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = x.shape
        device = x.device
        draw = torch.rand((batch, 5), generator=self.generator).to(device)
        chosen = self.allowed.to(device)[index] & (draw[:, 0] < self.probability)
        if not bool(chosen.any()):
            return x, y
        box = self.image_box.to(device)[index].float()                    # (B, 4)
        heart = y[:, 0] > 0.5
        rows, cols = heart.any(dim=2), heart.any(dim=1)                   # (B, H), (B, W)
        has_heart = rows.any(dim=1)
        ar_h = torch.arange(height, device=device).float()
        ar_w = torch.arange(width, device=device).float()
        big = float(max(height, width))
        hy0 = torch.where(rows, ar_h, big).amin(dim=1)
        hy1 = torch.where(rows, ar_h, -1.0).amax(dim=1) + 1
        hx0 = torch.where(cols, ar_w, big).amin(dim=1)
        hx1 = torch.where(cols, ar_w, -1.0).amax(dim=1) + 1
        # slices without heart: anchor on the centre of the image data
        cy, cx = (box[:, 0] + box[:, 1]) / 2, (box[:, 2] + box[:, 3]) / 2
        hy0, hy1 = torch.where(has_heart, hy0, cy), torch.where(has_heart, hy1, cy)
        hx0, hx1 = torch.where(has_heart, hx0, cx), torch.where(has_heart, hx1, cx)

        low, high = (s / self.pitch_mm for s in self.size_mm)
        size_h = low + draw[:, 1] * (high - low)
        size_w = low + draw[:, 2] * (high - low)
        size_h = torch.maximum(size_h, hy1 - hy0 + 2 * self.margin_px)
        size_w = torch.maximum(size_w, hx1 - hx0 + 2 * self.margin_px)
        # top-left so that the heart (with margin) is inside: y0 in [hy1+m-size, hy0-m]
        y_lo, y_hi = hy1 + self.margin_px - size_h, hy0 - self.margin_px
        x_lo, x_hi = hx1 + self.margin_px - size_w, hx0 - self.margin_px
        y0 = y_lo + draw[:, 3] * (y_hi - y_lo).clamp_min(0)
        x0 = x_lo + draw[:, 4] * (x_hi - x_lo).clamp_min(0)
        # keep it on the image data
        y0, y1 = torch.maximum(y0, box[:, 0]), torch.minimum(y0 + size_h, box[:, 1])
        x0, x1 = torch.maximum(x0, box[:, 2]), torch.minimum(x0 + size_w, box[:, 3])
        y0, y1, x0, x1 = y0.round(), y1.round(), x0.round(), x1.round()

        inside = ((ar_h.view(1, -1, 1) >= y0.view(-1, 1, 1)) & (ar_h.view(1, -1, 1) < y1.view(-1, 1, 1))
                  & (ar_w.view(1, 1, -1) >= x0.view(-1, 1, 1)) & (ar_w.view(1, 1, -1) < x1.view(-1, 1, 1)))
        flat = torch.where(inside, x[:, 0], torch.full_like(x[:, 0], float("nan"))).reshape(batch, -1)
        q = torch.tensor([p / 100.0 for p in self.percentile], device=device)
        bounds = torch.nanquantile(flat.float(), q, dim=1)
        lo, hi = bounds[0].view(-1, 1, 1), bounds[1].view(-1, 1, 1)
        span = (hi - lo)
        scaled = ((x[:, 0] - lo) / span.clamp_min(1e-6)).clamp(0, 1)
        scaled = torch.where((span > 0) & torch.isfinite(span), scaled, torch.zeros_like(scaled))
        cropped = torch.where(inside, scaled, torch.zeros_like(scaled)).unsqueeze(1)
        heart_in = torch.where(inside.unsqueeze(1), y, torch.zeros_like(y))

        # move the crop centre to the frame centre (integer shift)
        shift_y = ((height - 1) / 2 - (y0 + y1 - 1) / 2).round()
        shift_x = ((width - 1) / 2 - (x0 + x1 - 1) / 2).round()
        theta = torch.zeros((batch, 2, 3), device=device)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = -2.0 * shift_x / width
        theta[:, 1, 2] = -2.0 * shift_y / height
        grid = F.affine_grid(theta, [batch, 1, height, width], align_corners=False)
        moved = F.grid_sample(cropped.float(), grid, mode="bilinear", padding_mode="zeros",
                              align_corners=False)
        moved_y = F.grid_sample(heart_in.float(), grid, mode="nearest", padding_mode="zeros",
                                align_corners=False)
        mask = chosen.view(-1, 1, 1, 1)
        out_x = torch.where(mask, moved.to(x.dtype), x)
        out_y = torch.where(mask, moved_y.to(y.dtype), y)
        return out_x, out_y


def frame_image_box(image_shape, frame, device) -> torch.Tensor:
    """``(y0, y1, x0, x1)`` of the frame pixels that hold image data (from resampling ones)."""
    from .geometry import resample
    ones = torch.ones((1, *image_shape[-2:]), device=device)
    inside = resample(ones, frame)[0] > 0.5
    rows = torch.nonzero(inside.any(dim=1)).flatten()
    cols = torch.nonzero(inside.any(dim=0)).flatten()
    return torch.tensor([float(rows.min()), float(rows.max() + 1),
                         float(cols.min()), float(cols.max() + 1)])
