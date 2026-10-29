"""Stage 8: polar / Dirichlet fusion stage.

Pre-registration: JOURNAL.md, "этап 8 — полярная / дирихле-стадия; ПРЕДРЕГИСТРАЦИЯ".

``diag``   8.0 checks before any GPU run, on the 84 outer-training patients of one fold (maps of stage 5g, every
           patient predicted by a nested model that did not see it; the outer heldout is not touched):
           G1 round-trip fidelity, G2 band coverage of the true scar, G3 validity of the "scar grows from the
           endocardium" prior (monotone projection of the ground truth), G4 non-degeneracy of the ``conf`` weights.

``select``  8.2 inner selection on the 84 nested maps of a fold: every configuration (off, 3a grid fusion, 3b polar
           fusion, 3c polar fusion + monotone depth profile, monotone profile alone) x every threshold -> Dice of every
           patient and "any scar predicted" -> ``outputs/v4/polar/select_fold{k}.npz``.
``gate``    pilot gate (fold 0): best enabled configuration >= off + 0.01 (pathological Dice, 84) and a positive gain
           on the other half when selected on one half (stratified halves, both directions).

    python -I scripts/v4_polar.py diag --fold 0
    python -I scripts/v4_polar.py select --fold 0
    python -I scripts/v4_polar.py gate --fold 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardiomri_gpu import fusion, polar  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402

V4 = ROOT / "outputs" / "v4"
MAPS = V4 / "refine3d" / "maps"
OUT = V4 / "polar"

G1_MIN = 0.98
G3_RATIO = 0.90
G4_IQR, G4_AUROC = 0.05, 0.55


def dice_in(a: torch.Tensor, b: torch.Tensor, region: torch.Tensor) -> float | None:
    a, b = a & region, b & region
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return None
    return 2.0 * int((a & b).sum()) / total


def summary(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "min": float(v.min())}


def command_diag(args) -> None:
    started = time.perf_counter()
    items = torch.load(MAPS / f"fold_{args.fold}.pt", weights_only=False)
    rows = []
    pool_p, pool_y, pool_u = [], [], []
    slices_total = slices_framed = 0
    valid_rays = []
    for item in items:
        x = item["x"].float()
        y = item["y"].bool()
        p_myo, p_scar, u = x[1], x[2], x[3]
        frames = polar.volume_frames(p_myo)
        slices_total += len(frames)
        slices_framed += sum(f is not None for f in frames)
        valid_rays += [f.valid_rays for f in frames if f is not None]
        band = polar.band_volume(frames, p_scar.shape)

        rt_p = polar.from_polar(polar.to_polar(p_scar, frames), frames, p_scar)
        gt_polar = polar.to_polar(y.float(), frames)
        rt_y = polar.from_polar(gt_polar, frames, y.float())
        mono_y = polar.from_polar(polar.monotone_profile(gt_polar), frames, y.float())

        pathological = bool(y.any())
        row = {"case_id": item["case_id"], "dataset": item["dataset"], "pathological": pathological,
               "slices": len(frames), "framed": sum(f is not None for f in frames),
               "g1_p": dice_in(p_scar >= 0.5, rt_p >= 0.5, band),
               "g1_y": dice_in(y, rt_y >= 0.5, band),
               "g2_in_band": float((y & band).sum()) / float(y.sum()) if pathological else None,
               "g3_rt": dice_in(y, rt_y >= 0.5, band) if pathological else None,
               "g3_mono": dice_in(y, mono_y >= 0.5, band) if pathological else None}
        rows.append(row)
        pool_p.append(p_scar[band].numpy())
        pool_y.append(y[band].numpy())
        pool_u.append(u[band].numpy())

    p = np.concatenate(pool_p).astype(np.float64)
    yb = np.concatenate(pool_y).astype(np.float64)
    u = np.concatenate(pool_u).astype(np.float64)
    error = ((p >= 0.5) != (yb > 0.5)).astype(np.float64)
    p_cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, yb).predict(p)
    conf_p = np.maximum(p_cal, 1 - p_cal)
    err_u = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(u, error).predict(u)
    conf_u = 1 - err_u

    def weights_report(c: np.ndarray) -> dict:
        q25, q75 = np.percentile(c, [25, 75])
        return {"iqr": float(q75 - q25), "q25": float(q25), "q75": float(q75), "mean": float(c.mean()),
                "auroc_low_conf_for_error": float(roc_auc_score(error, -c))}

    g1p = summary([r["g1_p"] for r in rows])
    g1y = summary([r["g1_y"] for r in rows])
    path = [r for r in rows if r["pathological"]]
    g3 = [(r["g3_rt"], r["g3_mono"]) for r in path if r["g3_rt"] is not None and r["g3_mono"] is not None]
    g3_rt = float(np.mean([a for a, _ in g3]))
    g3_mono = float(np.mean([b for _, b in g3]))
    in_band = [r["g2_in_band"] for r in path]
    w_p, w_u = weights_report(conf_p), weights_report(conf_u)
    report = {
        "fold": args.fold, "patients": len(rows), "pathological": len(path),
        "slices": slices_total, "slices_framed": slices_framed,
        "valid_rays": summary(valid_rays),
        "band_pixels": int(p.size), "error_rate_in_band": float(error.mean()),
        "G1": {"p_scar": g1p, "gt": g1y,
               "pass": bool(g1p.get("median", 0) >= G1_MIN and g1y.get("median", 0) >= G1_MIN)},
        "G2": {"pooled_fraction_in_band": None, "per_patient": summary(in_band)},
        "G3": {"n": len(g3), "dice_round_trip": g3_rt, "dice_monotone": g3_mono, "ratio": g3_mono / g3_rt,
               "per_dataset": {}, "pass": bool(g3_mono / g3_rt >= G3_RATIO)},
        "G4": {"conf_p": w_p, "conf_old_u": w_u,
               "auroc_raw_u_for_error": float(roc_auc_score(error, u)),
               "pass_conf_p": bool(w_p["iqr"] >= G4_IQR and w_p["auroc_low_conf_for_error"] > G4_AUROC),
               "pass_conf_old_u": bool(w_u["iqr"] >= G4_IQR and w_u["auroc_low_conf_for_error"] > G4_AUROC)},
        "seconds": time.perf_counter() - started,
    }
    total_gt = sum(int(i["y"].sum()) for i in items)
    report["G2"]["pooled_fraction_in_band"] = (
        sum(r["g2_in_band"] * int(i["y"].sum()) for r, i in zip(rows, items) if r["pathological"]) / total_gt)
    for ds in sorted({r["dataset"] for r in path}):
        sub = [(r["g3_rt"], r["g3_mono"]) for r in path if r["dataset"] == ds and r["g3_mono"] is not None]
        report["G3"]["per_dataset"][ds] = {"n": len(sub), "dice_round_trip": float(np.mean([a for a, _ in sub])),
                                           "dice_monotone": float(np.mean([b for _, b in sub]))}
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write_json({"report": report, "patients": rows}, OUT / f"diag_fold{args.fold}.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.montage:
        montage(items, OUT / f"diag_fold{args.fold}_frames.png", args.montage)


def montage(items, path: Path, n: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(2026)
    chosen = rng.choice(len(items), size=min(n, len(items)), replace=False)
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3 * len(chosen)))
    for row, idx in enumerate(chosen):
        item = items[int(idx)]
        x = item["x"].float()
        frames = polar.volume_frames(x[1])
        framed = [s for s, f in enumerate(frames) if f is not None]
        for col, s in enumerate(np.linspace(0, len(framed) - 1, 3).round().astype(int) if framed else []):
            s = framed[s]
            ax = axes[row, col]
            ax.imshow(x[0, s].numpy(), cmap="gray")
            ax.contour(item["y"][s].numpy(), levels=[0.5], colors="r", linewidths=0.8)
            f = frames[s]
            a = 2 * np.pi * np.arange(len(f.r_endo)) / len(f.r_endo)
            for rad, colr in ((f.r_endo, "c"), (f.r_epi, "y")):
                ax.plot(f.centre[1] + rad * np.cos(a), f.centre[0] + rad * np.sin(a), colr, lw=0.6)
            ax.plot(f.centre[1], f.centre[0], "m+")
            ax.set_title(f"{item['case_id']} s{s}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"montage -> {path}")


# --------------------------------------------------------------------------- #
# 8.2: inner selection (pre-registered grids)
GRID = np.arange(0.05, 0.95 + 1e-9, 0.025, dtype=np.float32)
GAMMAS = (0.25, 0.5, 1.0, 2.0)
WZS = (0.0, 0.25, 0.5, 1.0)
SIGMA_XY = (1.0, 2.0, 4.0)
SIGMA_T = (2.0, 4.0, 8.0)
SIGMA_D = (0.0, 1.0, 2.0)
LAMBDAS = (0.5, 1.0)
TIE = 1e-4
GATE_GAIN = 0.01


def configurations() -> list[dict]:
    configs = [{"family": "off"}]
    for sigma in SIGMA_XY:
        for wz in WZS:
            for gamma in GAMMAS:
                configs.append({"family": "3a", "sigma": sigma, "wz": wz, "gamma": gamma})
    polar_fusions = [{"sigma_t": st, "sigma_d": sd, "wz": wz, "gamma": g}
                     for st in SIGMA_T for sd in SIGMA_D for wz in WZS for g in GAMMAS]
    configs += [{"family": "3b", **f} for f in polar_fusions]
    for lam in LAMBDAS:
        configs.append({"family": "mono", "lam": lam})
        configs += [{"family": "3c", **f, "lam": lam} for f in polar_fusions]
    return configs


def dice_grid(prob: torch.Tensor, truth: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Dice for every grid threshold (empty prediction and empty truth = 1) and "anything predicted"."""
    grid = torch.tensor(GRID, device=prob.device).view(-1, 1)
    pred = prob.flatten().unsqueeze(0) >= grid
    t = truth.flatten().bool().unsqueeze(0)
    inter = (pred & t).sum(1).double()
    npred = pred.sum(1).double()
    total = npred + t.sum().double()
    dice = torch.where(total == 0, torch.ones_like(inter), 2 * inter / total.clamp_min(1e-8))
    return dice.cpu().numpy(), (npred > 0).cpu().numpy()


@torch.no_grad()
def patient_outputs(item, configs: list[dict], device) -> tuple[np.ndarray, np.ndarray]:
    x = item["x"].float()
    y = item["y"].bool().to(device)
    p, u = x[2].to(device), x[3].to(device)
    a, b = fusion.evidence(p, u)
    stack = polar.PolarStack(polar.volume_frames(x[1]), p.shape, device)
    ap, bp = stack.to_polar(a), stack.to_polar(b)
    p0 = ap / bp.clamp_min(1e-12)
    fused_cache: dict[tuple, torch.Tensor] = {}
    dice = np.zeros((len(configs), len(GRID)), np.float32)
    anyp = np.zeros((len(configs), len(GRID)), bool)
    for c, cfg in enumerate(configs):
        fam = cfg["family"]
        if fam == "off":
            out = p
        elif fam == "3a":
            out = fusion.fuse_grid(a, b, cfg["sigma"], cfg["wz"], cfg["gamma"])
        else:
            if fam == "mono":
                fused = p0
            else:
                key = (cfg["sigma_t"], cfg["sigma_d"], cfg["wz"], cfg["gamma"])
                if key not in fused_cache:
                    fused_cache[key] = fusion.fuse_polar(ap, bp, *key)
                fused = fused_cache[key]
            if fam in ("3c", "mono"):
                fused = (1 - cfg["lam"]) * fused + cfg["lam"] * polar.monotone_profile(fused)
            out = stack.add_from_polar(p, (fused - p0) * stack.valid[:, None, None])
        dice[c], anyp[c] = dice_grid(out, y)
    return dice, anyp


def command_select(args) -> None:
    started = time.perf_counter()
    device = torch.device(args.device)
    items = torch.load(MAPS / f"fold_{args.fold}.pt", weights_only=False)
    configs = configurations()
    dice = np.zeros((len(configs), len(items), len(GRID)), np.float32)
    anyp = np.zeros((len(configs), len(items), len(GRID)), bool)
    for i, item in enumerate(items):
        dice[:, i], anyp[:, i] = patient_outputs(item, configs, device)
        if i % 10 == 0:
            print(f"fold {args.fold}: {i + 1}/{len(items)} patients, {time.perf_counter() - started:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"select_fold{args.fold}.npz", dice=dice, anyp=anyp,
                        case_id=np.array([it["case_id"] for it in items]),
                        dataset=np.array([it["dataset"] for it in items]),
                        pathological=np.array([bool(it["y"].any()) for it in items]),
                        configs=np.array(json.dumps(configs)))
    print(f"select fold {args.fold}: {len(configs)} configurations x {len(items)} patients, "
          f"{time.perf_counter() - started:.0f} s", flush=True)


def best_threshold(score: np.ndarray, false_normals: np.ndarray) -> int:
    """Max score; ties (<= TIE): fewer false normals, then closer to 0.5."""
    top = score.max()
    cand = np.flatnonzero(score >= top - TIE)
    return int(min(cand, key=lambda t: (false_normals[t], abs(GRID[t] - 0.5))))


def choose(dice: np.ndarray, anyp: np.ndarray, pathological: np.ndarray, configs: list[dict],
           allowed: np.ndarray | None = None) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Selected (configuration, threshold) and every configuration's (best score, its threshold)."""
    score = dice[:, pathological].mean(axis=1)                         # (C, T)
    normals = ~pathological
    fn = anyp[:, normals].mean(axis=1) if normals.any() else np.zeros_like(score)
    best_t = np.array([best_threshold(score[c], fn[c]) for c in range(len(configs))])
    best = score[np.arange(len(configs)), best_t]
    idx = np.arange(len(configs)) if allowed is None else np.flatnonzero(allowed)
    top = best[idx].max()
    cand = [c for c in idx if best[c] >= top - TIE]
    c_sel = min(cand, key=lambda c: (fn[c, best_t[c]], configs[c]["family"] != "off", configs[c].get("gamma", 0.0)))
    return int(c_sel), int(best_t[c_sel]), best, best_t


def boundary_flags(cfg: dict) -> list[str]:
    grids = {"sigma": SIGMA_XY, "wz": WZS, "gamma": GAMMAS, "sigma_t": SIGMA_T, "sigma_d": SIGMA_D, "lam": LAMBDAS}
    return [k for k, g in grids.items() if k in cfg and cfg[k] == max(g) and k != "lam"]


def halves(dataset: np.ndarray, pathological: np.ndarray, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    half = np.zeros(len(dataset), bool)
    for ds in np.unique(dataset):
        for pa in (False, True):
            idx = np.flatnonzero((dataset == ds) & (pathological == pa))
            idx = rng.permutation(idx)
            half[idx[::2]] = True
    return half


def command_gate(args) -> None:
    data = np.load(OUT / f"select_fold{args.fold}.npz")
    dice, anyp, path = data["dice"], data["anyp"], data["pathological"]
    configs = json.loads(str(data["configs"]))
    fams = np.array([c["family"] for c in configs])
    c_sel, t_sel, best, best_t = choose(dice, anyp, path, configs)
    off = 0
    on = fams != "off"
    c_on, t_on, _, _ = choose(dice, anyp, path, configs, allowed=on)
    gain_all = float(best[c_on] - best[off])

    half = halves(data["dataset"], path)
    split = []
    for sel_half in (half, ~half):
        ev_half = ~sel_half
        cs, ts, _, _ = choose(dice[:, sel_half], anyp[:, sel_half], path[sel_half], configs)
        _, t_off_sel, _, _ = choose(dice[:, sel_half], anyp[:, sel_half], path[sel_half], configs,
                                    allowed=fams == "off")
        ev_path = path & ev_half
        g = float(dice[cs][ev_path][:, ts].mean() - dice[off][ev_path][:, t_off_sel].mean())
        split.append({"selected": configs[cs], "threshold": float(GRID[ts]), "gain_on_other_half": g,
                      "inner_gain_on_selection_half": float(
                          dice[cs][path & sel_half][:, ts].mean() - dice[off][path & sel_half][:, t_off_sel].mean())})
    gain_split = float(np.mean([s["gain_on_other_half"] for s in split]))

    families = {}
    for fam in ("3a", "3b", "3c", "mono"):
        cf, tf, _, _ = choose(dice, anyp, path, configs, allowed=fams == fam)
        families[fam] = {"best": configs[cf], "threshold": float(GRID[tf]), "dice_path": float(best[cf]),
                         "gain_vs_off": float(best[cf] - best[off]),
                         "false_normals": float(anyp[cf][~path][:, tf].mean()) if (~path).any() else None,
                         "boundary": boundary_flags(configs[cf])}
    # in-plane only (3a with wz = 0): needed for the 8.3b condition
    inplane = (fams == "3a") & np.array([c.get("wz", -1) == 0.0 for c in configs])
    ci, ti, _, _ = choose(dice, anyp, path, configs, allowed=inplane)
    families["3a_wz0"] = {"best": configs[ci], "threshold": float(GRID[ti]), "dice_path": float(best[ci]),
                          "gain_vs_off": float(best[ci] - best[off])}
    order = np.argsort(-best)[:10]
    report = {
        "fold": args.fold, "patients": int(len(path)), "pathological": int(path.sum()),
        "configurations": len(configs),
        "off": {"dice_path": float(best[off]), "threshold": float(GRID[best_t[off]]),
                "false_normals": float(anyp[off][~path][:, best_t[off]].mean())},
        "selected": {"config": configs[c_sel], "threshold": float(GRID[t_sel]), "dice_path": float(best[c_sel])},
        "best_enabled": {"config": configs[c_on], "threshold": float(GRID[t_on]), "dice_path": float(best[c_on]),
                         "gain_vs_off": gain_all, "boundary": boundary_flags(configs[c_on])},
        "families": families,
        "split_half": split, "split_half_mean_gain": gain_split,
        "top10": [{"config": configs[c], "dice_path": float(best[c]), "threshold": float(GRID[best_t[c]])}
                  for c in order],
        "gate": {"gain_ge_0.01": gain_all >= GATE_GAIN, "split_gain_gt_0": gain_split > 0,
                 "pass": bool(gain_all >= GATE_GAIN and gain_split > 0)},
    }
    atomic_write_json(report, OUT / f"gate_fold{args.fold}.json")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    diag = sub.add_parser("diag")
    diag.add_argument("--fold", type=int, default=0)
    diag.add_argument("--montage", type=int, default=6)
    for name in ("select", "gate"):
        sp = sub.add_parser(name)
        sp.add_argument("--fold", type=int, default=0)
        sp.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"diag": command_diag, "select": command_select, "gate": command_gate}[args.command](args)


if __name__ == "__main__":
    main()
