"""Stage 10b: RV insertion-point model (RV cavity segmentation + insertion heat map) -- development CV.

Pre-registration: JOURNAL.md, "этап 10b — точки прикрепления ПЖ; ПРЕДРЕГИСТРАЦИЯ" (+ поправки v2, v3).

``cache``  training slices on the ROI grid (140 mm / 192 px, centred on the reference LV myocardium): LGE of MyoPS DE
           and CMR-MULTI LGE cv (all folds; the lockbox fold 4 is only stored, never sampled for training here),
           MyoPS C0 / T2 (same labels), cine ACDC aux + CMR-MULTI CINE aux -> ``outputs/v4/rv_model/cache.pt``.
``cv``     development CV over folds 0-3 (train on three, evaluate the fourth; aux: C0/T2 of training patients, all cine);
           evaluation as at inference: ROI from detector v2 of the fold, LV myocardium from MyoSegNet ``cv_nocmr_s2026``
           of the fold; estimators R (rule on predicted RV + myocardium) and H (two heat-map peaks).
           -> ``outputs/v4/rv_model/<tag>/{fold_k.pt, slices.csv, report.json, worst.png}``.

    python -I scripts/v4_rv_model.py cache
    python -I scripts/v4_rv_model.py cv --tag it1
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import polar, rv_insertion as rvi  # noqa: E402
from cardiomri_gpu.augment import AugmentConfig, augment_batch  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import CaseRecord, decode_label, load_case, manifest_records, set_pad_mode, window_scale  # noqa: E402
from cardiomri_gpu.geometry import centred_window, resample  # noqa: E402
from cardiomri_gpu.inference import locate_heart  # noqa: E402
from cardiomri_gpu.models import UNet2D  # noqa: E402
from v4_cv import MANIFEST, ROI_RULE  # noqa: E402
from v4_rv_points import PIXEL_MM, ROI_MM, ROI_PX, rv_mask  # noqa: E402

OUT = ROOT / "outputs/v4/rv_model"
V4 = ROOT / "outputs/v4"
LOCKBOX = 4
DEV_FOLDS = (0, 1, 2, 3)
SIGMA_PX = 2.0
MISSED_DEG = 90.0            # error assigned when an estimator finds no contact on a reference-contact slice
HEAT_MIN = 0.25
PEAK_SUPPRESS_PX = 12
CONTEXT = 0                  # iteration 4: neighbouring slices s-1, s+1 as extra input channels (set by --context)


# --------------------------------------------------------------------------- data
def heat_target(points, shape) -> np.ndarray:
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    out = np.zeros(shape, np.float32)
    for y, x in points:
        out = np.maximum(out, np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * SIGMA_PX ** 2)))
    return out


def roi_arrays(record, centre=None):
    set_pad_mode("masked")
    image, label, spacing = load_case(record, "cpu")
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    myo, _ = decode_label(label, record.dataset)
    rv = rv_mask(label, record.dataset)
    if centre is None:
        ys, xs = torch.nonzero(myo.any(dim=0), as_tuple=True)
        centre = (float(ys.float().mean()), float(xs.float().mean()))
    window = centred_window(centre[0], centre[1], spacing[:2], ROI_MM, ROI_PX)
    img = window_scale(image, window).numpy()
    myo_r = (resample(myo.float(), window, nearest=True) > 0.5).numpy()
    rv_r = (resample(rv.float(), window, nearest=True) > 0.5).numpy()
    return img, myo_r, rv_r, image, spacing


def lge_records(folds) -> list[CaseRecord]:
    return [r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("MyoPS", "CMR-MULTI-LGE"))
            if int(r.fold) in folds]


def myops_aux(record: CaseRecord, sequence: str) -> CaseRecord:
    path = Path(str(record.image).replace("_DE.nii.gz", f"_{sequence}.nii.gz"))
    assert path.is_file(), path
    return CaseRecord(f"{record.case_id}_{sequence}", path, record.label, record.split, record.dataset, record.fold)


def command_cache(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {"lge": lge_records((0, 1, 2, 3, 4))}
    groups["myops_aux"] = [myops_aux(r, s) for r in groups["lge"] if r.dataset == "MyoPS" for s in ("C0", "T2")]
    groups["cine"] = manifest_records(MANIFEST, roles=("aux",), datasets=("ACDC", "CMR-MULTI-CINE"))
    images, rvs, heats, meta = [], [], [], []
    started = time.perf_counter()
    for domain, records in groups.items():
        for record in records:
            img, myo, rv, _, _ = roi_arrays(record)
            for s in range(img.shape[0]):
                if not myo[s].any():
                    continue
                ins = rvi.insertion_points(myo[s], rv[s], PIXEL_MM)
                heat = heat_target(ins.points_yx if ins else [], img.shape[1:])
                images.append(torch.from_numpy(img[s]).half())
                rvs.append(torch.from_numpy(rv[s]))
                heats.append(torch.from_numpy(heat).half())
                meta.append({"domain": domain, "dataset": record.dataset, "case_id": record.case_id,
                             "patient": record.case_id.rsplit("_C0", 1)[0].rsplit("_T2", 1)[0],
                             "fold": int(record.fold), "slice": s, "contact": ins is not None})
        print(f"{domain}: {len(records)} records, {time.perf_counter() - started:.0f} s", flush=True)
    torch.save({"image": torch.stack(images), "rv": torch.stack(rvs), "heat": torch.stack(heats), "meta": meta},
               OUT / "cache.pt")
    print(pd.DataFrame(meta).groupby(["domain", "dataset"]).agg(slices=("slice", "size"), contact=("contact", "mean")))


# --------------------------------------------------------------------------- training
def build_net() -> torch.nn.Module:
    return UNet2D(1 + 2 * CONTEXT, 3, channels=(32, 64, 128, 256), cbam=True)


def neighbour_index(meta: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Cache positions of the slices s - 1 and s + 1 of the same case (the slice itself when absent)."""
    where = {(m["case_id"], m["slice"]): i for i, m in enumerate(meta)}
    prev = np.array([where.get((m["case_id"], m["slice"] - 1), i) for i, m in enumerate(meta)])
    nxt = np.array([where.get((m["case_id"], m["slice"] + 1), i) for i, m in enumerate(meta)])
    return prev, nxt


def volume_input(img: np.ndarray) -> torch.Tensor:
    """(S, H, W) ROI volume -> (S, 1 + 2 CONTEXT, H, W) network input."""
    x = torch.from_numpy(img).float()
    if not CONTEXT:
        return x.unsqueeze(1)
    idx = torch.arange(x.shape[0])
    return torch.stack([x[(idx - 1).clamp(min=0)], x, x[(idx + 1).clamp(max=x.shape[0] - 1)]], 1)


def loss_fn(out: torch.Tensor, rv: torch.Tensor, heat: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """RV terms only on samples with an RV label (``valid``; EMIDEC points in variant B have none)."""
    logits = out[:, :2].float()
    if valid is None:
        valid = torch.ones(rv.shape[0], dtype=torch.bool, device=rv.device)
    if valid.any():
        ce = F.cross_entropy(logits[valid], rv[valid].long())
        prob = torch.softmax(logits[valid], 1)[:, 1]
        inter = (prob * rv[valid]).sum((1, 2))
        dice = 1 - ((2 * inter + 1) / (prob.sum((1, 2)) + rv[valid].sum((1, 2)) + 1)).mean()
    else:
        ce = dice = logits.sum() * 0
    weight = 1 + 20 * heat
    mse = (weight * (out[:, 2].float() - heat) ** 2).mean()
    return ce + dice + 10 * mse


def train(cache: dict, index_by_domain: dict[str, np.ndarray], seed: int, device, steps: int = 6000,
          batch: int = 24, log=print, shares: dict | None = None) -> torch.nn.Module:
    torch.manual_seed(seed)
    net = build_net().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator(device=device).manual_seed(seed)
    aug = AugmentConfig()
    domains = [d for d, idx in index_by_domain.items() if len(idx)]
    shares = shares or {d: 1.0 / len(domains) for d in domains}
    counts = {d: max(1, int(round(batch * shares[d]))) for d in domains}
    img_all, rv_all, heat_all = cache["image"], cache["rv"], cache["heat"]
    prev, nxt = neighbour_index(cache["meta"])
    net.train()
    running = 0.0
    for step in range(steps):
        pick = np.concatenate([index_by_domain[d][torch.randint(len(index_by_domain[d]), (counts[d],),
                                                                generator=gen).numpy()] for d in domains])
        if CONTEXT:
            x = torch.stack([img_all[prev[pick]], img_all[pick], img_all[nxt[pick]]], 1).float().to(device)
        else:
            x = img_all[pick].float().unsqueeze(1).to(device)
        target = torch.stack([rv_all[pick].float(), heat_all[pick].float()], 1).to(device)
        x, target = augment_batch(x, target, aug, gen, intensity_channels=x.shape[1], noise_generator=noise_gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x.contiguous(memory_format=torch.channels_last))
        valid = cache["rv_valid"][pick].to(device) if "rv_valid" in cache else None
        loss = loss_fn(out, (target[:, 0] > 0.5).float(), target[:, 1], valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * float(loss) if step else float(loss)
        if (step + 1) % 1000 == 0:
            log(f"  step {step + 1}/{steps} loss {running:.4f}")
    return net.eval()


# --------------------------------------------------------------------------- evaluation
def heat_peaks(heat: np.ndarray) -> list[tuple[float, float, float]]:
    h = heat.copy()
    yy, xx = np.mgrid[0:h.shape[0], 0:h.shape[1]]
    peaks = []
    for _ in range(2):
        k = int(np.argmax(h))
        y, x = divmod(k, h.shape[1])
        peaks.append((float(y), float(x), float(h[y, x])))
        h[(yy - y) ** 2 + (xx - x) ** 2 <= PEAK_SUPPRESS_PX ** 2] = -np.inf
    return peaks


def angle(point, centre) -> float:
    return math.degrees(math.atan2(point[0] - centre[0], point[1] - centre[1])) % 360


def pair_error(points, ref: rvi.Insertion) -> tuple[float, float]:
    a = [angle(p, ref.centre) for p in points]
    g = ref.angles_deg
    s = (rvi.angular_difference(a[0], g[0]), rvi.angular_difference(a[1], g[1]))
    w = (rvi.angular_difference(a[1], g[0]), rvi.angular_difference(a[0], g[1]))
    return min(s, w, key=sum)


@torch.no_grad()
def evaluate_case(record, net, fold: int, config, geometry, device, contact_mm: float = rvi.CONTACT_MM,
                  heat_min: float = HEAT_MIN) -> list[dict]:
    from v4_scar_filter import load_fold
    set_pad_mode("masked")
    image, label, spacing = load_case(record, "cpu")
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    run = V4 / "cv_nocmr_s2026"
    nets = load_fold(run, fold, config, device)
    centre = locate_heart(image.to(device), spacing, nets["crop"], geometry["full_extent_mm"], geometry["full_size"],
                          0.5, geometry["percentile"], ROI_RULE)
    img, myo, rv, _, _ = roi_arrays(record, centre)
    thr = json.loads((run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))["myo"]
    x1 = torch.from_numpy(img).float().unsqueeze(1).to(device)
    p_myo = (torch.softmax(nets["myo"](x1).float(), 1)[:, 1] >= thr).cpu().numpy()
    out = net(volume_input(img).to(device)).float()
    p_rv = (torch.softmax(out[:, :2], 1)[:, 1] >= 0.5).cpu().numpy()
    heat = out[:, 2].cpu().numpy()
    rows = []
    for s in range(img.shape[0]):
        if not myo[s].any():
            continue
        ref = rvi.insertion_points(myo[s], rv[s], PIXEL_MM)
        est_r = rvi.insertion_points(p_myo[s], p_rv[s], PIXEL_MM, contact_mm=contact_mm) if p_myo[s].any() else None
        peaks = heat_peaks(heat[s])
        h_ok = all(p[2] >= heat_min for p in peaks)
        h_strict = all(p[2] >= HEAT_MIN for p in peaks)
        inter = (p_rv[s] & rv[s]).sum()
        row = {"case_id": record.case_id, "dataset": record.dataset, "fold": fold, "slice": s,
               "ref_contact": ref is not None, "r_contact": est_r is not None, "h_contact": h_ok,
               "f_contact": bool(h_ok or est_r is not None),
               "g_contact": bool(est_r is not None or h_strict),
               "rv_dice": float(2 * inter / max(1, p_rv[s].sum() + rv[s].sum())) if (p_rv[s].any() or rv[s].any()) else 1.0,
               "heat_peak2": peaks[1][2]}
        if est_r is not None:
            row["_est_angles"] = est_r.angles_deg
        elif h_strict and p_myo[s].any():
            cy, cx = (float(v) for v in np.argwhere(p_myo[s]).mean(axis=0))
            row["_est_angles"] = tuple(angle(p[:2], (cy, cx)) for p in peaks)
        if ref is not None:
            er = pair_error(est_r.points_yx, ref) if est_r else (MISSED_DEG, MISSED_DEG)
            eh = pair_error([p[:2] for p in peaks], ref) if h_ok else (MISSED_DEG, MISSED_DEG)
            ef = eh if h_ok else er
            eh_strict = pair_error([p[:2] for p in peaks], ref) if h_strict else (MISSED_DEG, MISSED_DEG)
            eg = er if est_r is not None else eh_strict
            row.update({"g_err1": eg[0], "g_err2": eg[1]})
            row["_ref_angles"] = ref.angles_deg
            row.update({"r_err1": er[0], "r_err2": er[1], "h_err1": eh[0], "h_err2": eh[1], "f_err1": ef[0],
                        "f_err2": ef[1], "ref_arc": ref.arc_deg})
        rows.append(row)
    found = [(r["slice"], r["_est_angles"]) for r in rows if "_est_angles" in r]
    for r in rows:
        r["g2_contact"] = bool(r["g_contact"] or found)
        if r["ref_contact"]:
            if r["g_contact"]:
                r["g2_err1"], r["g2_err2"] = r["g_err1"], r["g_err2"]
            elif found:
                _, a = min(found, key=lambda f: abs(f[0] - r["slice"]))
                g = r["_ref_angles"]
                st = (rvi.angular_difference(a[0], g[0]), rvi.angular_difference(a[1], g[1]))
                sw = (rvi.angular_difference(a[1], g[0]), rvi.angular_difference(a[0], g[1]))
                r["g2_err1"], r["g2_err2"] = min(st, sw, key=sum)
            else:
                r["g2_err1"] = r["g2_err2"] = MISSED_DEG
        r.pop("_est_angles", None)
        r.pop("_ref_angles", None)
    return rows


def summarise(frame: pd.DataFrame) -> dict:
    c = frame[frame.ref_contact]
    out = {"slices": int(len(frame)), "ref_contact_slices": int(len(c)),
           "patients": int(frame.case_id.nunique()), "rv_dice_mean": round(float(frame.rv_dice.mean()), 4)}
    for est in ("r", "h", "f", "g", "g2"):
        errs = np.concatenate([c[f"{est}_err1"], c[f"{est}_err2"]])
        per_patient = c.assign(e=(c[f"{est}_err1"] + c[f"{est}_err2"]) / 2).groupby("case_id").e.mean()
        found = c[f"{est}_contact"].to_numpy()
        out[est] = {"patient_mean_deg": round(float(per_patient.mean()), 2), "median_deg": round(float(np.median(errs)), 2),
                    "mean_deg": round(float(errs.mean()), 2), "le15": round(float((errs <= 15).mean()), 3),
                    "le30": round(float((errs <= 30).mean()), 3), "missed": round(float(1 - found.mean()), 3),
                    "found_median_deg": round(float(np.median(np.concatenate([c[f'{est}_err1'][found],
                                                                                c[f'{est}_err2'][found]]))), 2)
                    if found.any() else None,
                    "presence_acc": round(float((frame[f"{est}_contact"] == frame.ref_contact).mean()), 3)}
    return out


def command_cv(args) -> None:
    global CONTEXT
    CONTEXT = args.context
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = {"full_extent_mm": 360.0, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high)}
    folder = OUT / args.tag
    folder.mkdir(parents=True, exist_ok=True)
    cache = torch.load(OUT / "cache.pt", weights_only=False)
    meta = pd.DataFrame(cache["meta"])
    records = {r.case_id: r for r in lge_records(DEV_FOLDS)}
    rows = []
    log_path = folder / "train.log"

    def log(msg):
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")
    for k in [int(f) for f in args.folds.split(",")]:
        train_folds = [f for f in DEV_FOLDS if f != k]
        idx = {"lge": np.flatnonzero((meta.domain == "lge") & meta.fold.isin(train_folds)),
               "myops_aux": np.flatnonzero((meta.domain == "myops_aux") & meta.fold.isin(train_folds)),
               "cine": np.flatnonzero(meta.domain == "cine")}
        path = (OUT / args.models_from if args.models_from else folder) / f"fold_{k}.pt"
        if path.exists():
            net = build_net().to(device)
            net.load_state_dict(torch.load(path, weights_only=True))
            net.eval()
        else:
            t0 = time.perf_counter()
            log(f"fold {k}: train lge {len(idx['lge'])} / myops_aux {len(idx['myops_aux'])} / cine {len(idx['cine'])}")
            shares = json.loads(args.shares) if args.shares else None
            net = train(cache, idx, seed=args.seed + k, device=device, steps=args.steps, log=log, shares=shares)
            torch.save(net.state_dict(), path)
            log(f"fold {k}: {time.perf_counter() - t0:.0f} s")
        for case_id, record in records.items():
            if int(record.fold) == k:
                rows.extend(evaluate_case(record, net, k, config, geometry, device, args.contact_mm, args.heat_min))
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "slices.csv", index=False)
    report = {"all": summarise(frame), **{ds: summarise(g) for ds, g in frame.groupby("dataset")}}
    atomic_write_json(report, folder / "report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


@torch.no_grad()
def command_review(args) -> None:
    global CONTEXT
    CONTEXT = args.context
    """Montage of the worst development slices of an iteration (by the chosen estimator), for the error review."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from v4_scar_filter import load_fold
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = {"full_extent_mm": 360.0, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high)}
    folder = OUT / args.tag
    frame = pd.read_csv(folder / "slices.csv")
    c = frame[frame.ref_contact].copy()
    c["err"] = (c[f"{args.estimator}_err1"] + c[f"{args.estimator}_err2"]) / 2
    worst = c.sort_values("err", ascending=False).head(args.n)
    records = {r.case_id: r for r in lge_records(DEV_FOLDS)}
    cols = 4
    rows_n = math.ceil(len(worst) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 4 * rows_n))
    for ax, r in zip(np.atleast_1d(axes).ravel(), worst.itertuples()):
        record, k, s = records[r.case_id], int(r.fold), int(r.slice)
        net = build_net().to(device)
        net.load_state_dict(torch.load(folder / f"fold_{k}.pt", weights_only=True))
        net.eval()
        set_pad_mode("masked")
        image, _, spacing = load_case(record, "cpu")
        spacing = [float(v) for v in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
        run = V4 / "cv_nocmr_s2026"
        nets = load_fold(run, k, config, device)
        centre = locate_heart(image.to(device), spacing, nets["crop"], geometry["full_extent_mm"],
                              geometry["full_size"], 0.5, geometry["percentile"], ROI_RULE)
        img, myo, rv, _, _ = roi_arrays(record, centre)
        thr = json.loads((run / f"fold_{k}" / "thresholds.json").read_text("utf-8"))["myo"]
        x = torch.from_numpy(img[s:s + 1]).float().unsqueeze(1).to(device)
        p_myo = (torch.softmax(nets["myo"](x).float(), 1)[0, 1] >= thr).cpu().numpy()
        out = net(volume_input(img)[s:s + 1].to(device)).float()
        p_rv = (torch.softmax(out[:, :2], 1)[0, 1] >= 0.5).cpu().numpy()
        heat = out[0, 2].cpu().numpy()
        ref = rvi.insertion_points(myo[s], rv[s], PIXEL_MM)
        est = rvi.insertion_points(p_myo, p_rv, PIXEL_MM) if p_myo.any() else None
        lo, hi = np.percentile(img[s], (1, 99.5))
        ax.imshow(img[s], cmap="gray", vmin=lo, vmax=hi)
        ax.contour(myo[s].astype(float), [0.5], colors=["lime"], linewidths=0.6)
        ax.contour(rv[s].astype(float), [0.5], colors=["red"], linewidths=0.6)
        if p_rv.any():
            ax.contour(p_rv.astype(float), [0.5], colors=["orange"], linewidths=0.6, linestyles="dashed")
        if p_myo.any():
            ax.contour(p_myo.astype(float), [0.5], colors=["cyan"], linewidths=0.5, linestyles="dashed")
        if ref:
            ax.plot([p[1] for p in ref.points_yx], [p[0] for p in ref.points_yx], "o", color="red", ms=6, mfc="none")
        if est:
            ax.plot([p[1] for p in est.points_yx], [p[0] for p in est.points_yx], "x", color="orange", ms=7)
        for y0, x0, v in heat_peaks(heat):
            ax.plot([x0], [y0], "+", color="yellow", ms=8)
        ax.set_title(f"{r.case_id} s{s} err {r.err:.0f}° arc {r.ref_arc:.0f}° dice {r.rv_dice:.2f}", fontsize=7)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(worst):]:
        ax.axis("off")
    fig.suptitle("green GT myo, red GT RV + ref points (o); dashed orange pred RV + R points (x); cyan pred myo; "
                 "yellow + heat peaks", fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / f"worst_{args.estimator}.png", dpi=80)
    print(folder / f"worst_{args.estimator}.png")


# --------------------------------------------------------------------------- model-assisted annotation (protocol v3)
@torch.no_grad()
def case_estimates(record, net, fold: int, config, geometry, device, contact_mm: float = 6.0,
                   with_labels: bool = True) -> dict:
    """ROI arrays (detector v2 centre) and the G2 estimate of every slice with predicted myocardium:
    ``points`` [(y, x), (y, x)] on the ROI grid and ``source`` R / H / P (propagated)."""
    from v4_scar_filter import load_fold
    set_pad_mode("masked")
    image, label, spacing = load_case(record, "cpu")
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    run = V4 / "cv_nocmr_s2026"
    nets = load_fold(run, fold, config, device)
    centre = locate_heart(image.to(device), spacing, nets["crop"], geometry["full_extent_mm"], geometry["full_size"],
                          0.5, geometry["percentile"], ROI_RULE)
    if with_labels:
        img, myo, rv, _, _ = roi_arrays(record, centre)
    else:
        window = centred_window(centre[0], centre[1], spacing[:2], ROI_MM, ROI_PX)
        img = window_scale(image, window).numpy()
        myo_full, _ = decode_label(label, record.dataset)
        myo = (resample(myo_full.float(), window, nearest=True) > 0.5).numpy()
        rv = None
    thr = json.loads((run / f"fold_{fold}" / "thresholds.json").read_text("utf-8"))["myo"]
    x1 = torch.from_numpy(img).float().unsqueeze(1).to(device)
    p_myo = (torch.softmax(nets["myo"](x1).float(), 1)[:, 1] >= thr).cpu().numpy()
    out = net(volume_input(img).to(device)).float()
    p_rv = (torch.softmax(out[:, :2], 1)[:, 1] >= 0.5).cpu().numpy()
    heat = out[:, 2].cpu().numpy()
    est = {}
    for s in range(img.shape[0]):
        if not p_myo[s].any():
            continue
        r = rvi.insertion_points(p_myo[s], p_rv[s], PIXEL_MM, contact_mm=contact_mm)
        peaks = heat_peaks(heat[s])
        if r is not None:
            est[s] = {"points": [list(p) for p in r.points_yx], "source": "R"}
        elif all(p[2] >= HEAT_MIN for p in peaks):
            est[s] = {"points": [[p[0], p[1]] for p in peaks], "source": "H"}
    found = dict(est)
    for s in range(img.shape[0]):
        if s in est or not p_myo[s].any() or not found:
            continue
        near = min(found, key=lambda t: abs(t - s))
        frame = polar.slice_frame(p_myo[s].astype(np.float32), n_angles=360, n_depth=4)
        if frame is None:
            continue
        cy0, cx0 = (float(v) for v in np.argwhere(p_myo[near]).mean(axis=0))
        pts = []
        for y, x in found[near]["points"]:
            a = int(round(angle((y, x), (cy0, cx0)))) % 360
            r_epi = frame.r_epi[a]
            pts.append([frame.centre[0] + r_epi * math.sin(math.radians(a)),
                        frame.centre[1] + r_epi * math.cos(math.radians(a))])
        est[s] = {"points": pts, "source": "P"}
    return {"img": img, "myo": myo, "rv": rv, "p_myo": p_myo, "p_rv": p_rv, "est": est,
            "centre": [float(centre[0]), float(centre[1])]}


def render_assisted(case: dict, s: int, sid: str, path: Path, gt_myo) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = case["img"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 2, 1]})
    for ax, t in zip(axes, (s - 1, s, s + 1)):
        ax.axis("off")
        if not 0 <= t < img.shape[0]:
            continue
        lo, hi = np.percentile(img[t], (1, 99.5))
        ax.imshow(img[t], cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        if gt_myo is not None and gt_myo[t].any():
            ax.contour(gt_myo[t].astype(float), [0.5], colors=["lime"], linewidths=0.6)
        if case["p_rv"][t].any():
            ax.contour(case["p_rv"][t].astype(float), [0.5], colors=["orange"], linewidths=0.7, linestyles="dashed")
        ax.set_title(f"slice {t}" + (" (annotate)" if t == s else ""), fontsize=8)
    ax = axes[1]
    ax.axis("on")
    for t in range(0, 193, 16):
        ax.axhline(t - 0.5, color="yellow", lw=0.3, alpha=0.4)
        ax.axvline(t - 0.5, color="yellow", lw=0.3, alpha=0.4)
    ax.set_xticks(range(0, 193, 16))
    ax.set_yticks(range(0, 193, 16))
    ax.tick_params(labelsize=7)
    e = case["est"].get(s)
    if e:
        for label, (y, x) in zip("AB", e["points"]):
            ax.plot([x], [y], "x", color="red", ms=9, mew=2)
            ax.text(x + 3, y - 3, f"{label} ({y:.0f},{x:.0f})", color="red", fontsize=8)
    ax.set_title(f"{sid}: model {e['source'] if e else 'none'}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=85)
    plt.close(fig)


def command_calib3_render(args) -> None:
    global CONTEXT
    CONTEXT = 0
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = {"full_extent_mm": 360.0, "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high)}
    folder = OUT.parent / "rv_points" / "calib3"
    folder.mkdir(parents=True, exist_ok=True)
    used = set()
    for name in ("calib", "calib2"):
        for m in json.loads((OUT.parent / "rv_points" / name / "calib_meta.json").read_text("utf-8")):
            used.add((m["case_id"], m["slice"]))
    rng = np.random.default_rng(2028)
    dev = lge_records(DEV_FOLDS)
    myops = sorted([r for r in dev if r.dataset == "MyoPS"], key=lambda r: r.case_id)
    cmr = sorted([r for r in dev if r.dataset == "CMR-MULTI-LGE"], key=lambda r: r.case_id)
    chosen = [myops[i] for i in rng.choice(len(myops), 15, replace=False)] + \
             [cmr[i] for i in rng.choice(len(cmr), 15, replace=False)]
    order = rng.permutation(len(chosen))
    meta, ref, model = [], [], []
    nets = {}
    for k_out, idx in enumerate(order):
        record = chosen[idx]
        k = int(record.fold)
        if k not in nets:
            net = build_net().to(device)
            net.load_state_dict(torch.load(OUT / "it3" / f"fold_{k}.pt", weights_only=True))
            nets[k] = net.eval()
        case = case_estimates(record, nets[k], k, config, geometry, device)
        cand = [s for s in range(case["img"].shape[0]) if case["myo"][s].any()
                and (record.case_id, s) not in used
                and rvi.insertion_points(case["myo"][s], case["rv"][s], PIXEL_MM) is not None]
        if not cand:
            continue
        s = int(rng.choice(cand))
        r = rvi.insertion_points(case["myo"][s], case["rv"][s], PIXEL_MM)
        sid = f"calib3_{k_out:02d}"
        meta.append({"id": sid, "case_id": record.case_id, "dataset": record.dataset, "slice": s, "fold": k})
        ref.append({"id": sid, "centre": r.centre, "angles_deg": r.angles_deg, "points_yx": r.points_yx,
                    "arc_deg": r.arc_deg})
        e = case["est"].get(s)
        model.append({"id": sid, "points": e["points"] if e else None, "source": e["source"] if e else None})
        render_assisted(case, s, sid, folder / f"{sid}.png", case["myo"])
    atomic_write_json(meta, folder / "calib_meta.json")
    atomic_write_json(ref, folder / "calib_reference.json")
    atomic_write_json(model, folder / "calib_model.json")
    template = folder / "calib_annotations.csv"
    if not template.exists():
        template.write_text("id,y1,x1,y2,x2\n", encoding="utf-8")
    print(f"{len(meta)} slices -> {folder}")


# --------------------------------------------------------------------------- final models, EMIDEC annotation, lockbox
RECIPE_A = {"lge": 0.5, "myops_aux": 1 / 6, "cine": 1 / 3}
RECIPE_B = {"lge": 0.4, "emidec": 0.15, "myops_aux": 0.15, "cine": 0.3}
SEEDS = (2026, 2027, 2028)
EMIDEC_ANN = ROOT / "outputs/v4/rv_points/emidec"


def geometry_of(config) -> dict:
    return {"full_extent_mm": 360.0, "full_size": config.data.full_size,
            "percentile": (config.data.percentile_low, config.data.percentile_high)}


def emidec_records() -> list:
    return manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC",))


def emidec_cache(config, device) -> dict:
    """Training slices of my EMIDEC points (folds 0-3): ROI image of the annotation geometry, heat target, no RV."""
    ann = pd.read_csv(EMIDEC_ANN / "annotations.csv", dtype=str)
    ann = ann[ann.y1.str.strip().str.lower() != "skip"].astype({"y1": float, "x1": float, "y2": float, "x2": float,
                                                               "slice": int})
    meta = json.loads((EMIDEC_ANN / "meta.json").read_text("utf-8"))
    centres = {m["case_id"]: m["centre"] for m in meta}
    records = {r.case_id: r for r in emidec_records()}
    images, heats, rows = [], [], []
    for case_id, g in ann.groupby("case_id"):
        record = records[case_id]
        if int(record.fold) == LOCKBOX:
            continue
        set_pad_mode("masked")
        image, _, spacing = load_case(record, "cpu")
        spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
        c = centres[case_id]
        window = centred_window(c[0], c[1], spacing[:2], ROI_MM, ROI_PX)
        img = window_scale(image, window).numpy()
        for r in g.itertuples():
            images.append(torch.from_numpy(img[r.slice]).half())
            heats.append(torch.from_numpy(heat_target([(r.y1, r.x1), (r.y2, r.x2)], img.shape[1:])).half())
            rows.append({"domain": "emidec", "dataset": "EMIDEC", "case_id": case_id, "patient": case_id,
                         "fold": int(record.fold), "slice": int(r.slice), "contact": True})
    return {"image": torch.stack(images), "heat": torch.stack(heats), "meta": rows}


def merged_cache(variant: str, config, device) -> dict:
    cache = torch.load(OUT / "cache.pt", weights_only=False)
    cache["rv_valid"] = torch.ones(len(cache["meta"]), dtype=torch.bool)
    if variant == "B":
        e = emidec_cache(config, device)
        n = len(e["meta"])
        cache = {"image": torch.cat([cache["image"], e["image"]]),
                 "rv": torch.cat([cache["rv"], torch.zeros(n, *cache["rv"].shape[1:], dtype=cache["rv"].dtype)]),
                 "heat": torch.cat([cache["heat"], e["heat"]]),
                 "meta": cache["meta"] + e["meta"],
                 "rv_valid": torch.cat([cache["rv_valid"], torch.zeros(n, dtype=torch.bool)])}
    return cache


def command_final(args) -> None:
    global CONTEXT
    CONTEXT = 0
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    folder = OUT / f"final_{args.variant}"
    folder.mkdir(parents=True, exist_ok=True)
    cache = merged_cache(args.variant, config, device)
    meta = pd.DataFrame(cache["meta"])
    dev = meta.fold.isin(DEV_FOLDS)
    idx = {"lge": np.flatnonzero((meta.domain == "lge") & dev),
           "myops_aux": np.flatnonzero((meta.domain == "myops_aux") & dev),
           "cine": np.flatnonzero(meta.domain == "cine")}
    if args.variant == "B":
        idx["emidec"] = np.flatnonzero((meta.domain == "emidec") & dev)
    shares = RECIPE_B if args.variant == "B" else RECIPE_A
    for seed in [int(s) for s in args.seeds.split(",")]:
        path = folder / f"seed_{seed}.pt"
        if path.exists():
            continue
        t0 = time.perf_counter()
        print(f"{args.variant} seed {seed}: " + ", ".join(f"{d} {len(v)}" for d, v in idx.items()), flush=True)
        net = train(cache, idx, seed=seed, device=device, steps=9000, shares=shares)
        torch.save(net.state_dict(), path)
        print(f"  {time.perf_counter() - t0:.0f} s", flush=True)


def load_final(variant: str, seed: int, device) -> torch.nn.Module:
    net = build_net().to(device)
    net.load_state_dict(torch.load(OUT / f"final_{variant}" / f"seed_{seed}.pt", weights_only=True))
    return net.eval()


def command_emidec_render(args) -> None:
    """One figure per EMIDEC cv patient: the 3 middle slices with predicted myocardium, model A (seed 2026) points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    global CONTEXT
    CONTEXT = 0
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = geometry_of(config)
    EMIDEC_ANN.mkdir(parents=True, exist_ok=True)
    net = load_final("A", 2026, device)
    meta, model_rows = [], []
    for k, record in enumerate(sorted(emidec_records(), key=lambda r: r.case_id)):
        case = case_estimates(record, net, int(record.fold), config, geometry, device, with_labels=False)
        slices = [s for s in range(case["img"].shape[0]) if case["p_myo"][s].any()]
        if not slices:
            continue
        mid = len(slices) // 2
        chosen = slices[max(0, mid - 1): mid + 2]
        fig, axes = plt.subplots(1, len(chosen), figsize=(6.5 * len(chosen), 6.8))
        for ax, s in zip(np.atleast_1d(axes), chosen):
            img = case["img"][s]
            lo, hi = np.percentile(img, (1, 99.5))
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
            if case["myo"][s].any():
                ax.contour(case["myo"][s].astype(float), [0.5], colors=["lime"], linewidths=0.6)
            if case["p_rv"][s].any():
                ax.contour(case["p_rv"][s].astype(float), [0.5], colors=["orange"], linewidths=0.7,
                           linestyles="dashed")
            for t in range(0, 193, 16):
                ax.axhline(t - 0.5, color="yellow", lw=0.3, alpha=0.4)
                ax.axvline(t - 0.5, color="yellow", lw=0.3, alpha=0.4)
            ax.set_xticks(range(0, 193, 16))
            ax.set_yticks(range(0, 193, 16))
            ax.tick_params(labelsize=7)
            e = case["est"].get(s)
            if e:
                for label, (y, x) in zip("AB", e["points"]):
                    ax.plot([x], [y], "x", color="red", ms=9, mew=2)
                    ax.text(x + 3, y - 3, f"{label} ({y:.0f},{x:.0f})", color="red", fontsize=8)
            ax.set_title(f"{record.case_id} slice {s}: model {e['source'] if e else 'none'}", fontsize=9)
            model_rows.append({"case_id": record.case_id, "slice": s,
                               "points": e["points"] if e else None, "source": e["source"] if e else None})
        fig.tight_layout()
        fig.savefig(EMIDEC_ANN / f"emidec_{k:02d}_{record.case_id}.png", dpi=70)
        plt.close(fig)
        from cardiomri_gpu.inference import locate_heart as _lh  # noqa: F401  (centre is recomputed identically)
        meta.append({"case_id": record.case_id, "fold": int(record.fold), "slices": chosen,
                     "centre": case["centre"]})
    atomic_write_json(meta, EMIDEC_ANN / "meta.json")
    atomic_write_json(model_rows, EMIDEC_ANN / "model.json")
    print(f"{len(meta)} patients -> {EMIDEC_ANN}")


@torch.no_grad()
def command_lockbox(args) -> None:
    """A vs B (3 seeds each) on the lockbox fold and on EMIDEC fold 4 (my points); paired bootstrap per patient."""
    global CONTEXT
    CONTEXT = 0
    set_coupling("standard")
    device = torch.device("cuda")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    geometry = geometry_of(config)
    fold = args.fold        # LOCKBOX (4) = the one real run; a development fold = path check only (in-sample, not read)
    folder = OUT / ("lockbox" if fold == LOCKBOX else f"lockbox_pathcheck_f{fold}")
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    lock = [r for r in lge_records((fold,))]
    for variant in ("A", "B"):
        for seed in SEEDS:
            net = load_final(variant, seed, device)
            for record in lock:
                for r in evaluate_case(record, net, fold, config, geometry, device, 6.0, 0.15):
                    rows.append({**r, "variant": variant, "seed": seed, "set": "lockbox"})
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "slices.csv", index=False)
    c = frame[frame.ref_contact].assign(e=lambda d: (d.g2_err1 + d.g2_err2) / 2)
    per = c.groupby(["variant", "case_id", "dataset"]).e.mean().unstack(0)
    rng = np.random.default_rng(2026)
    diff = (per["B"] - per["A"]).to_numpy()
    boots = diff[rng.integers(0, len(diff), (10_000, len(diff)))].mean(1)
    report = {"patients": int(len(per)),
              "A": summarise(frame[frame.variant == "A"]), "B": summarise(frame[frame.variant == "B"]),
              "per_dataset": {v: {ds: summarise(g) for ds, g in frame[frame.variant == v].groupby("dataset")}
                              for v in ("A", "B")},
              "B_minus_A_patient_mean_deg": [round(float(diff.mean()), 2), round(float(np.percentile(boots, 2.5)), 2),
                                             round(float(np.percentile(boots, 97.5)), 2)]}
    report["B_better"] = report["B_minus_A_patient_mean_deg"][2] < 0
    # secondary: EMIDEC fold 4, reference = my points
    ann = pd.read_csv(EMIDEC_ANN / "annotations.csv", dtype=str)
    ann = ann[ann.y1.str.strip().str.lower() != "skip"].astype({"y1": float, "x1": float, "y2": float, "x2": float,
                                                               "slice": int})
    meta = {m["case_id"]: m for m in json.loads((EMIDEC_ANN / "meta.json").read_text("utf-8"))}
    records = {r.case_id: r for r in emidec_records() if int(r.fold) == fold}
    sec = []
    for variant in ("A", "B"):
        for seed in SEEDS:
            net = load_final(variant, seed, device)
            for case_id, record in records.items():
                case = case_estimates(record, net, fold, config, geometry, device, with_labels=False)
                for r in ann[ann.case_id == case_id].itertuples():
                    e = case["est"].get(r.slice)
                    if not case["p_myo"][r.slice].any():
                        continue
                    cy, cx = (float(v) for v in np.argwhere(case["p_myo"][r.slice]).mean(axis=0))
                    ref = [angle((r.y1, r.x1), (cy, cx)), angle((r.y2, r.x2), (cy, cx))]
                    if e is None:
                        err = (MISSED_DEG, MISSED_DEG)
                    else:
                        a = [angle(p, (cy, cx)) for p in e["points"]]
                        st = (rvi.angular_difference(a[0], ref[0]), rvi.angular_difference(a[1], ref[1]))
                        sw = (rvi.angular_difference(a[1], ref[0]), rvi.angular_difference(a[0], ref[1]))
                        err = min(st, sw, key=sum)
                    sec.append({"variant": variant, "seed": seed, "case_id": case_id, "slice": r.slice,
                                "e": (err[0] + err[1]) / 2})
    s = pd.DataFrame(sec)
    s.to_csv(folder / "emidec_fold4.csv", index=False)
    if len(s):
        per2 = s.groupby(["variant", "case_id"]).e.mean().unstack(0)
        d2 = (per2["B"] - per2["A"]).to_numpy()
        b2 = d2[rng.integers(0, len(d2), (10_000, len(d2)))].mean(1)
        report["emidec_fold4"] = {"patients": int(len(per2)), "A_mean": round(float(per2["A"].mean()), 2),
                                  "B_mean": round(float(per2["B"].mean()), 2),
                                  "B_minus_A": [round(float(d2.mean()), 2), round(float(np.percentile(b2, 2.5)), 2),
                                                round(float(np.percentile(b2, 97.5)), 2)]}
    atomic_write_json(report, folder / "report.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cache")
    cv = sub.add_parser("cv")
    cv.add_argument("--tag", required=True)
    cv.add_argument("--folds", default="0,1,2,3")
    cv.add_argument("--seed", type=int, default=2026)
    cv.add_argument("--steps", type=int, default=6000)
    cv.add_argument("--context", type=int, default=0, choices=(0, 1))
    cv.add_argument("--shares", default=None, help='batch shares per domain, JSON, e.g. {"lge":0.5,...}')
    cv.add_argument("--models-from", default=None, help="reuse the fold models of another tag (post-processing only)")
    cv.add_argument("--contact-mm", type=float, default=rvi.CONTACT_MM)
    cv.add_argument("--heat-min", type=float, default=HEAT_MIN)
    rv = sub.add_parser("review")
    rv.add_argument("--tag", required=True)
    rv.add_argument("--estimator", default="r", choices=("r", "h", "f", "g", "g2"))
    rv.add_argument("--n", type=int, default=16)
    rv.add_argument("--context", type=int, default=0, choices=(0, 1))
    sub.add_parser("calib3-render")
    fin = sub.add_parser("final")
    fin.add_argument("--variant", choices=("A", "B"), required=True)
    fin.add_argument("--seeds", default="2026,2027,2028")
    sub.add_parser("emidec-render")
    lb = sub.add_parser("lockbox")
    lb.add_argument("--fold", type=int, default=LOCKBOX, help="4 = lockbox (once); 0-3 = path check, not interpreted")
    args = parser.parse_args()
    {"cache": command_cache, "cv": command_cv, "review": command_review,
     "calib3-render": command_calib3_render, "final": command_final, "emidec-render": command_emidec_render,
     "lockbox": command_lockbox}[args.command](args)


if __name__ == "__main__":
    main()
