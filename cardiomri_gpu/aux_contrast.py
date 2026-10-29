"""Second contrast at the cascade input (v0.4, stage 11a).

MyoPS ships bSSFP (``C0``) and T2 series in the geometry of the LGE (``DE``) series.  On LGE the endocardial border in the
scar zone fades (bright scar next to bright blood); on C0 / T2 it stays visible (11a-0, ``scripts/v4_contrast_border.py``).
With the switch on, the ROI tensor of every case carries three extra channels after the LGE one:

    [LGE, C0, T2, flag]          flag = 1 when the series exist (MyoPS), else C0 = T2 = flag = 0 (EMIDEC, ...)

C0 / T2 are resampled with the LGE ROI window and scaled by the same in-window percentile rule, each series on its own.
MyoSegNet then has 1 + 3 input channels, ScarSegNet 3 + 3 (``[LGE, C0, T2, flag, p_myo, distance]``).  Training drops
the extra channels of a flagged slice with probability ``DROPOUT`` (:func:`modality_dropout`).

Process-wide switch (like the pad mode and the coupling): every script sets it explicitly and records it with its
outputs; the default (off) reproduces the single-channel pipeline bit for bit.  ``inference_off`` keeps the
architecture but zeroes the channels at inference (the 11a control ``aux_off``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

SERIES = ("C0", "T2")
EXTRA = len(SERIES) + 1            # C0, T2, flag
DROPOUT = 0.5                      # pre-registered (JOURNAL 2026-10-26, stage 11a); not tuned
_ENABLED = False
_INFERENCE_OFF = False


def set_aux_contrast(enabled: bool, inference_off: bool = False) -> None:
    global _ENABLED, _INFERENCE_OFF
    _ENABLED, _INFERENCE_OFF = bool(enabled), bool(inference_off)


def aux_enabled() -> bool:
    return _ENABLED


def extra_channels() -> int:
    return EXTRA if _ENABLED else 0


def series_paths(record) -> list[Path] | None:
    """C0 / T2 files of a MyoPS record (``..._DE.nii.gz`` -> ``..._C0.nii.gz``, ``..._T2.nii.gz``), else ``None``."""
    if str(record.dataset).upper() != "MYOPS":
        return None
    image = Path(record.image)
    if not image.name.endswith("_DE.nii.gz"):
        return None
    paths = [image.with_name(image.name.replace("_DE.nii.gz", f"_{s}.nii.gz")) for s in SERIES]
    return paths if all(p.is_file() for p in paths) else None


def load_aux(record, device: torch.device | str = "cpu", training: bool = False) -> torch.Tensor | None:
    """``(S, 2, H, W)`` raw C0 / T2 of ``record`` on ``device``, or ``None`` (switch off, no series, ``inference_off``)."""
    if not _ENABLED or (_INFERENCE_OFF and not training):
        return None
    paths = series_paths(record)
    if paths is None:
        return None
    from .nifti import read_nifti
    volumes = []
    for path in paths:
        data, _ = read_nifti(path)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim == 2:
            data = data[..., None]
        volumes.append(np.moveaxis(data, -1, 0))
    stacked = np.stack(volumes, axis=1)                     # (S, 2, H, W)
    return torch.from_numpy(np.ascontiguousarray(stacked)).to(device)


def attach(roi: torch.Tensor, aux: torch.Tensor | None, window, percentile: tuple[float, float]) -> torch.Tensor:
    """``roi (S, 1, R, R)`` -> ``(S, 1 + EXTRA, R, R)`` when the switch is on; unchanged otherwise."""
    if not _ENABLED:
        return roi
    from .datasets import window_scale
    s, _, h, w = roi.shape
    if aux is None:
        return torch.cat([roi, roi.new_zeros((s, EXTRA, h, w))], dim=1)
    if aux.shape[0] != s:
        raise ValueError(f"aux series have {aux.shape[0]} slices, LGE {s}")
    channels = [window_scale(aux[:, c], window, percentile).unsqueeze(1).to(roi.dtype) for c in range(aux.shape[1])]
    return torch.cat([roi, *channels, roi.new_ones((s, 1, h, w))], dim=1)


def modality_dropout(x: torch.Tensor, generator: torch.Generator, first: int = 1) -> torch.Tensor:
    """Zero channels ``first .. first + EXTRA`` (C0, T2, flag) of flagged samples with probability ``DROPOUT``.

    The draw is made on the CPU generator for every sample of the batch (reproducible regardless of the flags).
    """
    flag = x[:, first + EXTRA - 1].flatten(1).amax(dim=1) > 0.5
    drop = torch.rand(x.shape[0], generator=generator) < DROPOUT
    drop = drop.to(x.device) & flag
    if not bool(drop.any()):
        return x
    x = x.clone()
    x[drop, first:first + EXTRA] = 0.0
    return x
