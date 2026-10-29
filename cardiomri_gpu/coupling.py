"""How ScarSegNet sees the myocardium (v0.4, stage 5a: coupling ablation).

ScarSegNet's input is ``[LGE ROI, myocardium probability, normalised distance map]``.  In v1 the
myocardium channel at training time comes from MyoSegNet applied to its *own* training slices, where
it is nearly perfect and contains the scar; at inference MyoSegNet cuts bright scar out of the
myocardium (44 % of missed scar lies outside the predicted myocardium, v0.3.2 §10.13) and ScarSegNet,
which learned to trust the channel, follows it.  The modes:

* ``standard`` -- v1 (default);
* ``none``     -- channels 2-3 are zeros: ScarSegNet finds the myocardium itself;
* ``dilate``   -- the probability is dilated by ``DILATE_PX`` pixels (max-pool) before the distance map,
                  at training and inference, so scar just outside the predicted myocardium stays in the band;
* ``crossfit`` -- at training the channel comes from half-MyoSegNets that did not see the slice's patient
                  (built by the training script); at inference it is ``standard``.

The mode is a process-wide switch (like the pad mode): every v0.4 script sets it explicitly and records
it with its outputs.  The default reproduces v1 bit for bit.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from .edt import normalized_distance_channel

MODES = ("standard", "none", "dilate", "crossfit")
DILATE_PX = 5            # 5 px x 0.729 mm = 3.6 mm on the ROI grid (pre-registered)
_MODE = "standard"


def set_coupling(mode: str) -> None:
    global _MODE
    if mode not in MODES:
        raise ValueError(f"coupling must be one of {MODES}")
    _MODE = mode


def get_coupling() -> str:
    return _MODE


def myo_channels(probability: torch.Tensor, spacing: Sequence[float] = (1.0, 1.0)) -> torch.Tensor:
    """``(B, 1, H, W)`` myocardium probability -> the two conditioning channels ``(B, 2, H, W)``."""
    if _MODE == "none":
        return torch.zeros(probability.shape[0], 2, *probability.shape[-2:],
                           device=probability.device, dtype=probability.dtype)
    if _MODE == "dilate":
        probability = F.max_pool2d(probability.float(), 2 * DILATE_PX + 1, stride=1,
                                   padding=DILATE_PX).to(probability.dtype)
    distance = normalized_distance_channel(probability, 0.5, spacing)
    return torch.cat([probability, distance.to(probability.dtype)], dim=1)
