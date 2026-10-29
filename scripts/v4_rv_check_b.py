"""Stage 10b: pre-flight check of variant B training data (EMIDEC domain only from folds 0-3, no RV-mask loss on it,
ROI of the training slices = ROI of the rendered review images).

    python -I scripts/v4_rv_check_b.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v4_rv_model as m  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402


def main() -> None:
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    device = torch.device("cuda")
    cache = m.merged_cache("B", config, device)
    meta = pd.DataFrame(cache["meta"])
    e = meta.domain == "emidec"
    ann = pd.read_csv(m.EMIDEC_ANN / "annotations.csv", dtype=str)
    ann = ann[ann.y1.str.strip().str.lower() != "skip"]
    folds = {r.case_id: int(r.fold) for r in m.emidec_records()}
    expected = int(sum(folds[c] in m.DEV_FOLDS for c in ann.case_id))
    print(f"emidec rows {int(e.sum())} (expected labelled dev slices {expected}); folds {sorted(meta[e].fold.unique())}")
    assert int(e.sum()) == expected and set(meta[e].fold) <= set(m.DEV_FOLDS)
    assert not set(meta[e].case_id) & {c for c, f in folds.items() if f == m.LOCKBOX}
    valid = cache["rv_valid"]
    assert not valid[e.to_numpy()].any() and valid[(~e).to_numpy()].all()
    assert float(cache["rv"][e.to_numpy()].float().abs().sum()) == 0
    print("rv_valid: False on all emidec rows, True elsewhere; rv target zeros on emidec")
    # gradient of the RV logits is zero for EMIDEC samples
    idx = np.flatnonzero(e.to_numpy())[:4]
    out = torch.randn(len(idx), 3, *cache["image"].shape[1:], requires_grad=True)
    loss = m.loss_fn(out, cache["rv"][idx].float(), cache["heat"][idx].float(), valid[idx])
    loss.backward()
    g = out.grad
    print(f"grad |RV logits| {float(g[:, :2].abs().sum()):.3g}, grad |heat| {float(g[:, 2].abs().sum()):.3g}")
    assert float(g[:, :2].abs().sum()) == 0 and float(g[:, 2].abs().sum()) > 0
    # lockbox fold of the LGE domains is never in the B training index
    dev = meta.fold.isin(m.DEV_FOLDS)
    for d in ("lge", "myops_aux", "emidec"):
        assert not (meta[(meta.domain == d) & dev].fold == m.LOCKBOX).any()
    # ROI alignment with the rendered review image (one patient per dev fold)
    net = m.load_final("A", 2026, device)
    geometry = m.geometry_of(config)
    records = {r.case_id: r for r in m.emidec_records()}
    rows = meta[e].reset_index()
    for f in m.DEV_FOLDS:
        r = rows[rows.fold == f].iloc[0]
        with torch.no_grad():
            case = m.case_estimates(records[r.case_id], net, f, config, geometry, device, with_labels=False)
        img = case["img"][int(r.slice)]
        diff = float(np.abs(img - cache["image"][int(r["index"])].float().numpy()).max())
        hy, hx = np.unravel_index(int(cache["heat"][int(r["index"])].float().argmax()), img.shape)
        print(f"fold {f} {r.case_id} slice {r.slice}: max |img diff| {diff:.3g}, heat peak at ({hy},{hx})")
        assert diff < 1e-2
    print("OK")


if __name__ == "__main__":
    main()
