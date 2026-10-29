"""Stage 11d-0: self-consistency audit of the scar-contour annotation (after Zhu & Xu, MICCAI 2026, arXiv 2607.05965).

Pre-registration: JOURNAL.md, "11d-0 + развитие Дирихле ...; ПРЕДРЕГИСТРАЦИЯ до кода".

Principle: image patches that look alike should carry alike masks.  Patches (21 x 21 px = 15 mm on the common ROI grid,
radial direction from the slice's myocardium centroid along +x, min-max per patch, circle of radius 10 px) are centred on
the scar / healthy-myocardium contour of the GT of the 105 cv patients.  For every patch the k = 64 nearest patches of
*other* patients by image MSE are found; d_M = 1 - IoU of the scar masks; residual r = (mu_k - d_M) / (sigma_k + 1e-6)
against the d_M mean / SD of the pair's d_I quantile bin (100 bins); patch score R = median r; patient score P = mean R
(lower = less consistent with image-alike regions of other patients).

``validate``: detector check -- 10 repetitions, 20 % of the pathological patients get their scar shifted by 2 px (half
dilated inside the myocardium, half eroded), AUROC of P (perturbed vs not); also 1 px.  Gate: mean AUROC (2 px) >= 0.75.
``real``: scores of the actual annotation, link to the ens3 error (Spearman, bootstrap over patients).

    python -I scripts/v4_label_consistency.py validate
    python -I scripts/v4_label_consistency.py real
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import build_physical_cache, manifest_records, set_pad_mode  # noqa: E402
from v4_cv import CENTRE_RULE, MANIFEST, PAD_MODE  # noqa: E402

OUT = ROOT / "outputs/v4/label_consistency"
HALF, K, BINS = 10, 64, 100
SEED, B = 2026, 10_000
SIZE = 2 * HALF + 1
_yy, _xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
CIRCLE = torch.from_numpy((_yy ** 2 + _xx ** 2) <= HALF ** 2)


def load_cache():
    set_pad_mode(PAD_MODE)
    records = manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))
    cache = build_physical_cache(records, "cpu", 140.0, 192, 360.0, 256, (1.0, 99.0), with_full_frame=False,
                                 centre_rule=CENTRE_RULE)
    return records, cache


def perturb(target: torch.Tensor, px: int, dilate: bool) -> torch.Tensor:
    """Shift the scar contour of ``(S, H, W)`` labels by ``px`` (3 x 3 max-pool steps), inside the myocardium."""
    myo = target >= 1
    scar = (target == 2).float().unsqueeze(1)
    for _ in range(px):
        scar = F.max_pool2d(scar, 3, 1, 1) if dilate else -F.max_pool2d(-scar, 3, 1, 1)
    scar = (scar[:, 0] > 0.5) & myo
    out = myo.long()
    out[scar] = 2
    return out


def extract(image: torch.Tensor, target: torch.Tensor, case_index: torch.Tensor):
    """Patches at the scar / healthy-myocardium contour of every slice: image (P, D), mask (P, D) bool, patient (P,)."""
    circle = CIRCLE.flatten()
    ims, mks, pts = [], [], []
    v = torch.arange(-HALF, HALF + 1, dtype=torch.float32)
    du, dv = torch.meshgrid(v, v, indexing="xy")                        # du along +x of the patch (radial), dv across
    for s in range(target.shape[0]):
        t = target[s]
        scar, healthy = t == 2, t == 1
        if not scar.any() or not healthy.any():
            continue
        neighbour = torch.zeros_like(scar)
        neighbour[1:] |= healthy[:-1]
        neighbour[:-1] |= healthy[1:]
        neighbour[:, 1:] |= healthy[:, :-1]
        neighbour[:, :-1] |= healthy[:, 1:]
        contour = (scar & neighbour).nonzero().float()                  # (n, 2) y, x
        if len(contour) == 0:
            continue
        cy, cx = (t >= 1).nonzero().float().mean(0)
        theta = torch.atan2(contour[:, 0] - cy, contour[:, 1] - cx)     # radial direction in image (y, x)
        cos, sin = torch.cos(theta)[:, None, None], torch.sin(theta)[:, None, None]
        px = contour[:, 1, None, None] + du * cos - dv * sin
        py = contour[:, 0, None, None] + du * sin + dv * cos
        h, w = t.shape
        grid = torch.stack([px / (w - 1) * 2 - 1, py / (h - 1) * 2 - 1], dim=-1)   # (n, S, S, 2)
        grid = grid.reshape(1, -1, SIZE, 2)
        img = F.grid_sample(image[s][None, None].float(), grid, mode="bilinear", align_corners=True)
        msk = F.grid_sample((t == 2).float()[None, None], grid, mode="nearest", align_corners=True)
        img = img.reshape(-1, SIZE * SIZE)[:, circle]
        msk = msk.reshape(-1, SIZE * SIZE)[:, circle] > 0.5
        lo, hi = img.min(1, keepdim=True).values, img.max(1, keepdim=True).values
        ims.append((img - lo) / (hi - lo).clamp_min(1e-6))
        mks.append(msk)
        pts.append(torch.full((len(img),), int(case_index[s])))
    return torch.cat(ims), torch.cat(mks), torch.cat(pts)


def scores(images: torch.Tensor, masks: torch.Tensor, patient: torch.Tensor, device) -> np.ndarray:
    """Patch score R (median residual over the K image-nearest patches of other patients)."""
    x = images.to(device)
    m = masks.to(device)
    pid = patient.to(device)
    norms = (x * x).sum(1)
    d_i, d_m = [], []
    for start in range(0, len(x), 2048):
        q = x[start:start + 2048]
        dist = norms[start:start + 2048, None] + norms[None] - 2 * q @ x.T
        dist[pid[start:start + 2048, None] == pid[None]] = float("inf")
        val, idx = torch.topk(dist, K, dim=1, largest=False)
        qm = m[start:start + 2048, None]                                # (c, 1, D)
        nm = m[idx]                                                     # (c, K, D)
        inter = (qm & nm).sum(-1).float()
        union = (qm | nm).sum(-1).float()
        d_m.append(torch.where(union > 0, 1 - inter / union.clamp_min(1), torch.zeros_like(union)).cpu())
        d_i.append((val.clamp_min(0) / x.shape[1]).cpu())
    d_i, d_m = torch.cat(d_i).numpy(), torch.cat(d_m).numpy()
    edges = np.quantile(d_i, np.linspace(0, 1, BINS + 1))
    b = np.clip(np.searchsorted(edges, d_i, side="right") - 1, 0, BINS - 1)
    mu = np.bincount(b.ravel(), d_m.ravel(), BINS) / np.maximum(np.bincount(b.ravel(), minlength=BINS), 1)
    sq = np.bincount(b.ravel(), d_m.ravel() ** 2, BINS) / np.maximum(np.bincount(b.ravel(), minlength=BINS), 1)
    sd = np.sqrt(np.maximum(sq - mu ** 2, 0))
    r = (mu[b] - d_m) / (sd[b] + 1e-6)
    return np.median(r, axis=1)


def patient_scores(r: np.ndarray, patient: torch.Tensor, n: int) -> np.ndarray:
    p = patient.numpy()
    total = np.bincount(p, r, n)
    count = np.bincount(p, minlength=n)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def auroc(flagged_scores: np.ndarray, other: np.ndarray) -> float:
    """P(score of a perturbed patient < score of an unperturbed one); ties count half."""
    a, b = flagged_scores[:, None], other[None]
    return float(((a < b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


def command_validate(args) -> None:
    records, cache = load_cache()
    device = torch.device(args.device)
    n = len(records)
    path = np.array([bool(r.has_scar) for r in records])
    rng = np.random.default_rng(SEED)
    out = {"n_patients": n, "n_pathological": int(path.sum()), "runs": []}
    started = time.perf_counter()
    for px in (2, 1):
        aucs = []
        for rep in range(10):
            chosen = rng.choice(np.flatnonzero(path), size=int(round(0.2 * path.sum())), replace=False)
            dilate = {int(c): (i % 2 == 0) for i, c in enumerate(chosen)}
            target = cache.target.clone()
            for c, dil in dilate.items():
                sel = cache.case_index == c
                target[sel] = perturb(cache.target[sel], px, dil)
            ims, mks, pts = extract(cache.roi_image[:, 0], target, cache.case_index)
            r = scores(ims, mks, pts, device)
            p = patient_scores(r, pts, n)
            flagged = np.zeros(n, bool)
            flagged[chosen] = True
            ok = path & ~np.isnan(p)
            a = auroc(p[ok & flagged], p[ok & ~flagged])
            a_dil = auroc(p[ok & flagged & np.array([dilate.get(i, False) for i in range(n)])], p[ok & ~flagged])
            a_ero = auroc(p[ok & flagged & np.array([i in dilate and not dilate[i] for i in range(n)])], p[ok & ~flagged])
            aucs.append(a)
            out["runs"].append({"px": px, "rep": rep, "auroc": round(a, 4), "auroc_dilated": round(a_dil, 4),
                                "auroc_eroded": round(a_ero, 4), "n_patches": int(len(r)),
                                "perturbed_without_patches": int((flagged & np.isnan(p)).sum())})
            print(f"{px} px rep {rep}: AUROC {a:.3f} (dil {a_dil:.3f}, ero {a_ero:.3f}), {len(r)} patches, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
        out[f"auroc_{px}px"] = {"mean": round(float(np.mean(aucs)), 4), "min": round(float(np.min(aucs)), 4),
                                "max": round(float(np.max(aucs)), 4)}
    out["gate_2px_ge_0.75"] = bool(out["auroc_2px"]["mean"] >= 0.75)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, OUT / "validate.json")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


def spearman_ci(x: np.ndarray, y: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    rho = spearmanr(x, y).statistic
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        boots.append(spearmanr(x[i], y[i]).statistic)
    return [round(float(rho), 3), round(float(np.nanpercentile(boots, 2.5)), 3),
            round(float(np.nanpercentile(boots, 97.5)), 3)]


def command_real(args) -> None:
    records, cache = load_cache()
    ims, mks, pts = extract(cache.roi_image[:, 0], cache.target, cache.case_index)
    r = scores(ims, mks, pts, torch.device(args.device))
    p = patient_scores(r, pts, len(records))
    patients = pd.DataFrame({"case_id": [x.case_id for x in records], "dataset": [x.dataset for x in records],
                             "pathological": [bool(x.has_scar) for x in records], "P": p,
                             "n_patches": np.bincount(pts.numpy(), minlength=len(records))})
    audit = pd.read_csv(ROOT / "outputs/v4/error_audit/patients.csv")
    fp = audit.fp_false_comp + audit.fp_excess
    fn = audit.fn_missed_out + audit.fn_missed_in + audit.fn_partial_out + audit.fn_partial_in
    denom = (2 * audit.tp + fp + fn).clip(lower=1)
    audit = audit.assign(one_minus_dice=1 - audit.dice_scar, excess_share=audit.fp_excess / denom,
                         boundary_share=audit.err_boundary / denom)
    merged = patients.merge(audit[["case_id", "one_minus_dice", "excess_share", "boundary_share"]], on="case_id")
    sel = merged[merged.pathological & merged.P.notna()]
    report = {"n_patches": int(len(r)), "share_R_below_-2": round(float((r < -2).mean()), 4),
              "R_quantiles": {q: round(float(np.quantile(r, q)), 3) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95)},
              "P_by_dataset": {d: [round(float(g.P.mean()), 3), round(float(g.P.std()), 3), int(g.P.notna().sum())]
                               for d, g in merged[merged.pathological].groupby("dataset")},
              "n_pathological_scored": int(len(sel))}
    for col in ("one_minus_dice", "excess_share", "boundary_share"):
        report[f"spearman_P_vs_{col}"] = spearman_ci(sel.P.to_numpy(), sel[col].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT / "patients.csv", index=False)
    np.save(OUT / "patch_R.npy", r)
    atomic_write_json(report, OUT / "real.json")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("validate", "real"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"validate": command_validate, "real": command_real}[args.command](args)


if __name__ == "__main__":
    main()
