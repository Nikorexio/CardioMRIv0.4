"""Stage 11d-0b: signed scar-contour offset against image-alike regions of other patients (replaces IoU of 11d-0).

Pre-registration: JOURNAL.md, "11d-0b — смещение контура вместо IoU; ПРЕДРЕГИСТРАЦИЯ до кода".

Patch centres: a 2-px grid over the GT myocardium of slices with scar, points within 6 px of the scar / healthy-myocardium
contour (the contour does not pass through the centre).  Patch as 11d-0 (21 x 21, radial orientation, min-max, circle
R = 10); the mask is replaced by the signed distance to the scar contour (SDF, px, < 0 inside the scar, clipped to +-5).
Pair: s_ij = mean(SDF_i - SDF_j) over circle pixels with |SDF_i| <= 3 or |SDF_j| <= 3 (> 0: the scar of i is narrower);
k = 64 image-nearest patches of other patients; patch S_i = median s_ij; patient P = mean S_i (px).

    python -I scripts/v4_label_offset.py validate
    python -I scripts/v4_label_offset.py real
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from v4_label_consistency import CIRCLE, HALF, K, SEED, SIZE, auroc, load_cache, perturb, spearman_ci  # noqa: E402

OUT = ROOT / "outputs/v4/label_offset"
BAND, NEAR, CLIP, STRIDE = 6.0, 3.0, 5.0, 2


def extract(image: torch.Tensor, target: torch.Tensor, case_index: torch.Tensor):
    """Image patches (P, D), SDF patches (P, D) and patient ids (P,) on the 2-px grid near the scar contour."""
    circle = CIRCLE.flatten()
    v = torch.arange(-HALF, HALF + 1, dtype=torch.float32)
    du, dv = torch.meshgrid(v, v, indexing="xy")
    ims, sdfs, pts = [], [], []
    for s in range(target.shape[0]):
        t = target[s].numpy()
        scar, healthy, myo = t == 2, t == 1, t >= 1
        if not scar.any() or not healthy.any():
            continue
        contour = scar & ndimage.binary_dilation(healthy, ndimage.generate_binary_structure(2, 1))
        if not contour.any():
            continue
        sdf = np.where(scar, 0.5 - ndimage.distance_transform_edt(scar),
                       ndimage.distance_transform_edt(~scar) - 0.5).clip(-CLIP, CLIP).astype(np.float32)
        near = ndimage.distance_transform_edt(~contour) <= BAND
        grid = np.zeros_like(myo)
        grid[::STRIDE, ::STRIDE] = True
        centres = np.argwhere(grid & myo & near).astype(np.float32)
        if len(centres) == 0:
            continue
        centres = torch.from_numpy(centres)
        cy, cx = np.argwhere(myo).mean(0)
        theta = torch.atan2(centres[:, 0] - float(cy), centres[:, 1] - float(cx))
        cos, sin = torch.cos(theta)[:, None, None], torch.sin(theta)[:, None, None]
        px = centres[:, 1, None, None] + du * cos - dv * sin
        py = centres[:, 0, None, None] + du * sin + dv * cos
        h, w = t.shape
        g = torch.stack([px / (w - 1) * 2 - 1, py / (h - 1) * 2 - 1], dim=-1).reshape(1, -1, SIZE, 2)
        img = F.grid_sample(image[s][None, None].float(), g, mode="bilinear", align_corners=True)
        sd = F.grid_sample(torch.from_numpy(sdf)[None, None], g, mode="bilinear", padding_mode="border",
                           align_corners=True)
        img = img.reshape(-1, SIZE * SIZE)[:, circle]
        sd = sd.reshape(-1, SIZE * SIZE)[:, circle]
        lo, hi = img.min(1, keepdim=True).values, img.max(1, keepdim=True).values
        ims.append((img - lo) / (hi - lo).clamp_min(1e-6))
        sdfs.append(sd)
        pts.append(torch.full((len(img),), int(case_index[s])))
    return torch.cat(ims), torch.cat(sdfs), torch.cat(pts)


def offsets(images: torch.Tensor, sdfs: torch.Tensor, patient: torch.Tensor, device) -> np.ndarray:
    """Patch offset S_i (px): median over the K image-nearest patches of other patients of mean(SDF_i - SDF_j) near contours."""
    x, f, pid = images.to(device), sdfs.to(device), patient.to(device)
    norms = (x * x).sum(1)
    out = []
    for start in range(0, len(x), 2048):
        q = x[start:start + 2048]
        dist = norms[start:start + 2048, None] + norms[None] - 2 * q @ x.T
        dist[pid[start:start + 2048, None] == pid[None]] = float("inf")
        idx = torch.topk(dist, K, dim=1, largest=False).indices
        fq = f[start:start + 2048, None]                                # (c, 1, D)
        fn = f[idx]                                                     # (c, K, D)
        near = ((fq.abs() <= NEAR) | (fn.abs() <= NEAR)).float()
        s = ((fq - fn) * near).sum(-1) / near.sum(-1).clamp_min(1)
        s = torch.where(near.sum(-1) > 0, s, torch.full_like(s, float("nan")))
        out.append(torch.nanmedian(s, dim=1).values.cpu())
    return torch.cat(out).numpy()


def patient_offsets(s: np.ndarray, patient: torch.Tensor, n: int) -> np.ndarray:
    frame = pd.DataFrame({"p": patient.numpy(), "s": s}).dropna()
    mean = frame.groupby("p").s.mean()
    out = np.full(n, np.nan)
    out[mean.index.to_numpy()] = mean.to_numpy()
    return out


def command_validate(args) -> None:
    records, cache = load_cache()
    device = torch.device(args.device)
    n = len(records)
    path = np.array([bool(r.has_scar) for r in records])
    rng = np.random.default_rng(SEED)
    out = {"n_patients": n, "runs": []}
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
            ims, sdf, pts = extract(cache.roi_image[:, 0], target, cache.case_index)
            p = patient_offsets(offsets(ims, sdf, pts, device), pts, n)
            flagged = np.zeros(n, bool)
            flagged[chosen] = True
            dil = np.array([dilate.get(i, False) for i in range(n)])
            ero = np.array([i in dilate and not dilate[i] for i in range(n)])
            ok = path & ~np.isnan(p)
            a = auroc(-np.abs(p[ok & flagged]), -np.abs(p[ok & ~flagged]))
            a_dil = auroc(p[ok & flagged & dil], p[ok & ~flagged])            # dilated: P < 0
            a_ero = auroc(-p[ok & flagged & ero], -p[ok & ~flagged])          # eroded: P > 0
            aucs.append(a)
            out["runs"].append({"px": px, "rep": rep, "auroc_abs": round(a, 4), "auroc_dilated_neg": round(a_dil, 4),
                                "auroc_eroded_pos": round(a_ero, 4), "n_patches": int(len(pts)),
                                "mean_P_dilated": round(float(np.nanmean(p[flagged & dil])), 3),
                                "mean_P_eroded": round(float(np.nanmean(p[flagged & ero])), 3),
                                "sd_P_unperturbed": round(float(np.nanstd(p[path & ~flagged])), 3)})
            print(f"{px} px rep {rep}: |P| AUROC {a:.3f} (dil {a_dil:.3f}, ero {a_ero:.3f}); "
                  f"P dil {out['runs'][-1]['mean_P_dilated']}, ero {out['runs'][-1]['mean_P_eroded']}, "
                  f"SD others {out['runs'][-1]['sd_P_unperturbed']}; {len(pts)} patches, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
        out[f"auroc_abs_{px}px"] = {"mean": round(float(np.mean(aucs)), 4), "min": round(float(np.min(aucs)), 4),
                                    "max": round(float(np.max(aucs)), 4)}
    out["gate_2px_ge_0.75"] = bool(out["auroc_abs_2px"]["mean"] >= 0.75)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, OUT / "validate.json")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


def command_real(args) -> None:
    records, cache = load_cache()
    ims, sdf, pts = extract(cache.roi_image[:, 0], cache.target, cache.case_index)
    s = offsets(ims, sdf, pts, torch.device(args.device))
    p = patient_offsets(s, pts, len(records))
    patients = pd.DataFrame({"case_id": [x.case_id for x in records], "dataset": [x.dataset for x in records],
                             "pathological": [bool(x.has_scar) for x in records], "P": p})
    audit = pd.read_csv(ROOT / "outputs/v4/error_audit/patients.csv")
    fp = audit.fp_false_comp + audit.fp_excess
    fn = audit.fn_missed_out + audit.fn_missed_in + audit.fn_partial_out + audit.fn_partial_in
    denom = (2 * audit.tp + fp + fn).clip(lower=1)
    audit = audit.assign(one_minus_dice=1 - audit.dice_scar, excess_share=audit.fp_excess / denom,
                         boundary_share=audit.err_boundary / denom)
    merged = patients.merge(audit[["case_id", "one_minus_dice", "excess_share", "boundary_share"]], on="case_id")
    sel = merged[merged.pathological & merged.P.notna()]
    report = {"n_patches": int(len(s)), "patch_S_quantiles": {q: round(float(np.nanquantile(s, q)), 3)
                                                              for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
              "P_mean_sd_by_dataset": {d: [round(float(g.P.mean()), 3), round(float(g.P.std()), 3), int(len(g))]
                                       for d, g in sel.groupby("dataset")},
              "P_sd_all": round(float(sel.P.std()), 3), "n_pathological_scored": int(len(sel))}
    for col in ("excess_share", "one_minus_dice", "boundary_share"):
        report[f"spearman_P_vs_{col}"] = spearman_ci(sel.P.to_numpy(), sel[col].to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT / "patients.csv", index=False)
    np.save(OUT / "patch_S.npy", s)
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
