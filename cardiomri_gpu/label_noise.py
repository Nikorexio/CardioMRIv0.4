"""Controlled annotation ambiguity for training / validation labels (v0.4, stage 11h).

Every patient's scar contour is moved by a fixed signed distance delta ~ N(0, sd^2) mm (drawn once per patient from its id
and the seed; > 0 grows), inside the GT myocardium -- the systematic per-patient contour offset measured in stage 11d-0b.
Applied to the training cache (ROI grid) and to the validation targets that tune the thresholds (image grid); the
out-of-fold scoring keeps the clean labels.

Process-wide switch (like the pad mode): scripts set it explicitly and record it; the default (sd = 0) changes nothing.
"""
from __future__ import annotations

import zlib
from typing import Sequence

import numpy as np
import torch
from scipy import ndimage

_SD_MM = 0.0
_GREY_SD = 0.0
_SEED = 0
GREY_MM, GREY_Z, MIN_REMOTE, MIN_GREY = 10.0, (2.0, 5.0), 30, 20


def set_label_shift(sd_mm: float, seed: int = 0) -> None:
    global _SD_MM, _SEED
    _SD_MM, _SEED = float(sd_mm), int(seed)


def set_label_grey(sd: float, seed: int = 0) -> None:
    """Stage 11h-2 block B: re-label the grey zone with another inclusion share q = clip(r_e + N(0, sd^2), 0, 1)."""
    global _GREY_SD, _SEED
    _GREY_SD, _SEED = float(sd), int(seed)


def label_shift_sd() -> float:
    return _SD_MM


def patient_delta(case_id: str) -> float:
    """The patient's contour offset in mm (0 when the switch is off)."""
    if _SD_MM <= 0:
        return 0.0
    rng = np.random.default_rng(zlib.crc32(f"{case_id}|{_SEED}".encode()))
    return float(rng.normal(0.0, _SD_MM))


def shift_classes(classes: torch.Tensor, spacing: Sequence[float], case_id: str,
                  image: torch.Tensor | None = None) -> torch.Tensor:
    """``(S, H, W)`` labels in {0, 1, 2} -> labels with the scar contour moved by the patient's delta (mm) and, when the
    grey-zone switch is on (needs ``image``), the grey zone re-labelled (:func:`grey_relabel`).

    Contour shift: half-pixel signed distance (contour between pixel centres); a pixel is scar when its signed distance
    (< 0 inside) is <= delta.  Growth only inside the myocardium; slices without scar are unchanged.
    """
    delta = patient_delta(case_id)
    if delta == 0.0 and (_GREY_SD <= 0 or image is None):
        return classes
    sp = (float(spacing[0]), float(spacing[1]))
    arr = classes.detach().cpu().numpy()
    out = arr.copy()
    if delta != 0.0:
        step = 0.5 * (sp[0] + sp[1])
        for k in range(arr.shape[0]):
            myo, scar = arr[k] >= 1, arr[k] == 2
            if not scar.any():
                continue
            sdf = np.where(scar, -(ndimage.distance_transform_edt(scar, sampling=sp) - step / 2),
                           ndimage.distance_transform_edt(~scar, sampling=sp) - step / 2)
            out[k] = np.where(myo, 1, 0) + ((sdf <= delta) & myo)
    if _GREY_SD > 0 and image is not None:
        out = grey_relabel(out, image.detach().float().cpu().numpy(), sp, case_id)
    return torch.from_numpy(out).to(classes.device, classes.dtype)


def _robust(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    return med, max(1.4826 * float(np.median(np.abs(values - med))), 1e-6)


def grey_zone(arr: np.ndarray, image: np.ndarray, spacing: tuple[float, float]):
    """Grey zone of one patient: ``(grey, dist_out, dist_in)`` or ``None``.

    z per slice against the remote myocardium (myocardium > 10 mm from scar, >= 30 px, else pooled); grey zone =
    myocardium within 10 mm of the scar with 2 <= z < 5 (>= 20 px).
    """
    myo, scar = arr >= 1, arr == 2
    if not scar.any():
        return None
    dist_out = np.full(arr.shape, np.inf)
    dist_in = np.zeros(arr.shape)
    remote = []
    for k in range(arr.shape[0]):
        if scar[k].any():
            dist_out[k] = ndimage.distance_transform_edt(~scar[k], sampling=spacing)
            dist_in[k] = ndimage.distance_transform_edt(scar[k], sampling=spacing)
        remote.append(image[k][myo[k] & ~scar[k] & (dist_out[k] > GREY_MM)])
    pool = np.concatenate(remote)
    if len(pool) < MIN_REMOTE:
        pool = image[myo & ~scar]
    if len(pool) < MIN_REMOTE:
        return None
    mu_p, sd_p = _robust(pool)
    z = np.zeros(arr.shape)
    for k in range(arr.shape[0]):
        mu, sd = _robust(remote[k]) if len(remote[k]) >= MIN_REMOTE else (mu_p, sd_p)
        z[k] = (image[k] - mu) / sd
    grey = myo & (dist_out <= GREY_MM) & (z >= GREY_Z[0]) & (z < GREY_Z[1])
    return (grey, dist_out, dist_in) if int(grey.sum()) >= MIN_GREY else None


def grey_relabel(arr: np.ndarray, image: np.ndarray, spacing: tuple[float, float], case_id: str) -> np.ndarray:
    """Another expert's grey-zone convention for one patient (``(S, H, W)`` labels and image, same geometry).

    Grey zone G and expert share r_e = scar share of G (:func:`grey_zone`); new share q = clip(r_e + N(0, sd^2), 0, 1)
    (drawn from the case id and the seed).  q > r_e: add the non-scar G pixels closest to the scar; q < r_e: remove the
    scar G pixels closest to its boundary.  Outside G nothing changes.
    """
    zone = grey_zone(arr, image, spacing)
    if zone is None:
        return arr
    grey, dist_out, dist_in = zone
    myo, scar = arr >= 1, arr == 2
    n = int(grey.sum())
    r_e = float(scar[grey].mean())
    rng = np.random.default_rng(zlib.crc32(f"grey|{case_id}|{_SEED}".encode()))
    q = float(np.clip(r_e + rng.normal(0.0, _GREY_SD), 0.0, 1.0))
    change = int(round((q - r_e) * n))
    new = scar.copy()
    if change > 0:
        cand = np.flatnonzero((grey & ~scar).ravel())
        new.ravel()[cand[np.argsort(dist_out.ravel()[cand], kind="stable")][:change]] = True
    elif change < 0:
        cand = np.flatnonzero((grey & scar).ravel())
        new.ravel()[cand[np.argsort(dist_in.ravel()[cand], kind="stable")][:-change]] = False
    return np.where(myo, 1, 0) + new
