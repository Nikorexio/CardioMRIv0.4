"""Stage 8: polar unwrapping of the myocardium and the monotone depth profile."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from cardiomri_gpu import polar


def ring(h=192, w=192, cy=96.0, cx=100.0, r_in=20.0, r_out=30.0):
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cy, xx - cx)
    return ((r >= r_in) & (r <= r_out)).astype(np.float32), r


def test_isotonic_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.random((50, 13))
    w = rng.random((50, 13)) + 0.1
    ours = polar.isotonic_decreasing(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    for i in range(50):
        ref = IsotonicRegression(increasing=False).fit_transform(np.arange(13), x[i], sample_weight=w[i])
        assert np.allclose(ours[i], ref, atol=1e-5)


def test_ring_frame_and_round_trip():
    mask, r = ring()
    frame = polar.slice_frame(mask)
    assert frame is not None
    assert abs(frame.centre[0] - 96) < 0.5 and abs(frame.centre[1] - 100) < 0.5
    assert np.allclose(frame.r_endo, 20, atol=1.0) and np.allclose(frame.r_epi, 30, atol=1.0)
    # a map smooth in the plane survives the round trip inside the band
    yy, xx = np.mgrid[0:192, 0:192]
    smooth = torch.from_numpy((0.5 + 0.5 * np.sin(xx / 9.0) * np.cos(yy / 11.0)).astype(np.float32))[None]
    frames = [frame]
    back = polar.from_polar(polar.to_polar(smooth, frames), frames, torch.zeros_like(smooth))
    band = frame.band
    assert float((back[0][band] - smooth[0][band]).abs().max()) < 0.03
    # pixels outside the band come from the base unchanged
    assert float(back[0][~band].abs().max()) == 0.0


def test_monotone_keeps_subendocardial_and_flattens_midwall():
    mask, r = ring()
    frames = [polar.slice_frame(mask)]
    sub = torch.from_numpy(((r >= 18) & (r <= 25)).astype(np.float32))[None]       # from the endocardium
    mid = torch.from_numpy(((r >= 24) & (r <= 27)).astype(np.float32))[None]       # mid-wall
    for vol, kept in ((sub, True), (mid, False)):
        p = polar.to_polar(vol, frames)
        back = polar.from_polar(polar.monotone_profile(p), frames, vol)
        truth = vol[0] > 0.5
        inter = ((back[0] >= 0.5) & truth).sum().item()
        dice = 2 * inter / ((back[0] >= 0.5).sum().item() + truth.sum().item())
        assert (dice > 0.9) if kept else (dice < 0.5)


def test_no_myocardium_gives_no_frame():
    assert polar.slice_frame(np.zeros((64, 64), np.float32)) is None
    vol = torch.rand(1, 64, 64)
    frames = [None]
    assert torch.equal(polar.from_polar(polar.to_polar(vol, frames), frames, vol), vol)
