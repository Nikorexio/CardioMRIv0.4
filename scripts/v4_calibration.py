"""Stage 7a: calibration of the scar probability and of the Dirichlet uncertainty u = K/S.

Pre-registration: JOURNAL.md, "этап 7a — калибровка вероятностей и u; ПРЕДРЕГИСТРАЦИЯ".

``collect``  per fold: the three ``cv_nocmr_s*`` cascades and their mean (ens3) on the inner-validation (fit) and the
             held-out (evaluation) patients, on the ROI grid; region R = GT myocardium | predicted myocardium.
             Recalibration maps are fitted on validation only; per held-out patient the binned statistics are stored.
``report``   ECE / MCE / Brier / NLL, AUROC and AURC of u, patient-level risk-coverage, bootstrap CIs over patients.

    python -I scripts/v4_calibration.py collect
    python -I scripts/v4_calibration.py report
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
from scipy import stats
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import v4_refine3d as r3  # noqa: E402  (setup, centre_of)
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import class_target, load_case, manifest_records, window_scale  # noqa: E402
from cardiomri_gpu.geometry import centred_window, resample  # noqa: E402
from cardiomri_gpu.inference import scar_pass  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_nested_thresholds import load_cascade  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "calibration"
SEEDS = (2026, 2027, 2028)
SYSTEMS = ("s2026", "s2027", "s2028", "ens3")
N_CAL = 15            # ECE bins
N_U = 512             # u / confidence histogram bins on [0, 1]
T_GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 121))


@torch.no_grad()
def outputs(record, members, crop, geometry, device):
    """Per member: 3-class probs (S,3,H,W), u (S,H,W), p_myo (S,H,W); GT class (S,H,W) -- ROI grid."""
    image, label, spacing = load_case(record, device)
    centre = r3.centre_of(image, spacing, crop, geometry)
    sp = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    window = centred_window(centre[0], centre[1], sp[:2], geometry["roi_extent_mm"], geometry["roi_size"])
    roi = window_scale(image, window, geometry["percentile"]).unsqueeze(1)
    res = []
    for m in members:
        p_myo = torch.softmax(m["myo"].eval()(roi).float(), dim=1)[:, 1:2]
        out = scar_pass(m["scar"], roi, p_myo, window.pitch_mm, "myosegnet")
        res.append({"p": out["probs"].float(), "u": out["uncertainty"].float()[:, 0], "myo": p_myo[:, 0]})
    gt = resample(class_target(label, record.dataset).float(), window, nearest=True).long()
    return res, gt


def system_maps(res, name):
    if name == "ens3":
        return {k: torch.stack([r[k] for r in res]).mean(0) for k in ("p", "u", "myo")}
    return res[SYSTEMS.index(name)]


def temperature(p: torch.Tensor, T: float) -> torch.Tensor:
    logp = torch.log(p.clamp_min(1e-8)) / T
    return torch.softmax(logp, dim=1)


def fit_temperature(p3: torch.Tensor, y: torch.Tensor) -> float:
    """p3 (n,3), y (n,) on R of validation -> T minimising the 3-class NLL."""
    best, best_t = np.inf, 1.0
    for T in T_GRID:
        nll = float(-torch.log(temperature(p3, float(T)).gather(1, y.view(-1, 1)).clamp_min(1e-8)).mean())
        if nll < best:
            best, best_t = nll, float(T)
    return best_t


def fit_isotonic(x: np.ndarray, y: np.ndarray, increasing: bool) -> IsotonicRegression:
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 201)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, max(len(edges) - 2, 0))
    cnt = np.bincount(idx, minlength=len(edges)).astype(float)
    hit = np.bincount(idx, weights=y.astype(float), minlength=len(edges))
    mx = np.bincount(idx, weights=x, minlength=len(edges)) / np.maximum(cnt, 1)
    keep = cnt > 0
    iso = IsotonicRegression(increasing=increasing, out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(mx[keep], hit[keep] / cnt[keep], sample_weight=cnt[keep])
    return iso


def binned(conf: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(N_CAL, 3): count, sum of confidence, sum of outcome."""
    b = np.clip((conf * N_CAL).astype(int), 0, N_CAL - 1)
    return np.stack([np.bincount(b, minlength=N_CAL), np.bincount(b, weights=conf, minlength=N_CAL),
                     np.bincount(b, weights=truth, minlength=N_CAL)], axis=1)


def hist(score: np.ndarray, err: np.ndarray) -> np.ndarray:
    """(N_U, 2): count and errors per score bin on [0, 1]."""
    b = np.clip((score * N_U).astype(int), 0, N_U - 1)
    return np.stack([np.bincount(b, minlength=N_U), np.bincount(b, weights=err, minlength=N_U)], axis=1)


def command_collect(args) -> None:
    config, geometry, device = r3.setup(args.device)
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    out_dir = OUT if args.family == "nocmr" else OUT / args.family
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, fits = [], {}
    started = time.perf_counter()
    for fold in range(5):
        runs = [V4 / f"cv_{args.family}_s{s}" / f"fold_{fold}" for s in SEEDS]
        splits = [json.loads((r / "split.json").read_text("utf-8")) for r in runs]
        assert all(s == splits[0] for s in splits)
        members = [load_cascade(r / "models", config, device) for r in runs]
        thr = [json.loads((r / "thresholds.json").read_text("utf-8")) for r in runs]
        t_scar = {**{f"s{s}": thr[i]["scar"] for i, s in enumerate(SEEDS)}, "ens3": float(np.mean([t["scar"] for t in thr]))}
        crop = detector(fold, config, device)
        # ---- fit on validation
        val = {n: {"p": [], "y": [], "u": [], "err": []} for n in SYSTEMS}
        for case_id in splits[0]["val"]:
            res, gt = outputs(index[case_id], members, crop, geometry, device)
            for n in SYSTEMS:
                m = system_maps(res, n)
                region = (gt >= 1) | (m["myo"] >= 0.5)
                p3 = m["p"].permute(0, 2, 3, 1)[region]
                y = gt[region]
                err = ((p3[:, 2] >= t_scar[n]) != (y == 2)).float()
                val[n]["p"].append(p3.cpu()); val[n]["y"].append(y.cpu()); val[n]["u"].append(m["u"][region].cpu())
                val[n]["err"].append(err.cpu())
        fitted = {}
        for n in SYSTEMS:
            p3, y = torch.cat(val[n]["p"]), torch.cat(val[n]["y"])
            u, err = torch.cat(val[n]["u"]).numpy(), torch.cat(val[n]["err"]).numpy()
            T = fit_temperature(p3, y)
            fitted[n] = {"T": T, "iso_p": fit_isotonic(p3[:, 2].numpy().astype(float), (y == 2).numpy(), True),
                         "iso_u": fit_isotonic(u.astype(float), err, True)}
            fits[f"{fold}/{n}"] = {"T": T, "val_pixels": int(len(y)), "val_scar_share": float((y == 2).float().mean()),
                                   "val_error_rate": float(err.mean())}
        # ---- evaluate on held-out
        for case_id in splits[0]["heldout"]:
            record = index[case_id]
            res, gt = outputs(record, members, crop, geometry, device)
            for n in SYSTEMS:
                m = system_maps(res, n)
                region = (gt >= 1) | (m["myo"] >= 0.5)
                p3 = m["p"].permute(0, 2, 3, 1)[region]
                y = gt[region]
                truth = (y == 2).cpu().numpy().astype(float)
                p_raw = p3[:, 2].cpu().numpy().astype(float)
                p_t = temperature(p3, fitted[n]["T"])[:, 2].cpu().numpy().astype(float)
                p_iso = fitted[n]["iso_p"].predict(p_raw)
                u = m["u"][region].cpu().numpy().astype(float)
                err = ((p_raw >= t_scar[n]) != (truth > 0)).astype(float)
                u_iso = fitted[n]["iso_u"].predict(u)
                maxp = p3.max(dim=1).values.cpu().numpy().astype(float)
                row = {"fold": fold, "system": n, "dataset": record.dataset, "case_id": case_id,
                       "pathological": bool((gt == 2).any()), "n": int(len(truth)),
                       "mean_u_pred_myo": float(m["u"][m["myo"] >= 0.5].mean()) if bool((m["myo"] >= 0.5).any()) else float("nan")}
                for label, conf in (("raw", p_raw), ("temp", p_t), ("iso", p_iso)):
                    row[f"cal_{label}"] = binned(conf, truth).tolist()
                    row[f"brier_{label}"] = float(((conf - truth) ** 2).sum())
                    row[f"nll_{label}"] = float(-(truth * np.log(np.clip(conf, 1e-8, 1))
                                                  + (1 - truth) * np.log(np.clip(1 - conf, 1e-8, 1))).sum())
                row["calu_raw"] = binned(np.clip(u, 0, 1), err).tolist()
                row["calu_iso"] = binned(u_iso, err).tolist()
                row["hist_u"] = hist(np.clip(u, 0, 1), err).tolist()
                row["hist_conf"] = hist(1 - maxp, err).tolist()
                row["errors"] = float(err.sum())
                rows.append(row)
        print(f"fold {fold}: {time.perf_counter() - started:.0f} s", flush=True)
    with open(out_dir / "patients.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    atomic_write_json(fits, out_dir / "fits.json")


# --------------------------------------------------------------------------- #
def ece_from(b: np.ndarray) -> tuple[float, float, float]:
    """b (N_CAL, 3) -> ECE, MCE, mean(confidence) - mean(outcome)."""
    n = b[:, 0]
    ok = n > 0
    gap = np.abs(b[ok, 1] / n[ok] - b[ok, 2] / n[ok])
    return float((gap * n[ok]).sum() / n.sum()), float(gap.max()), float((b[:, 1].sum() - b[:, 2].sum()) / n.sum())


def auroc_aurc(h: np.ndarray) -> tuple[float, float, float]:
    """h (N_U, 2): count, errors per score bin (higher score = less certain). AUROC(errors), AURC, base error rate."""
    cnt, er = h[:, 0], h[:, 1]
    ok = cnt - er
    # AUROC: P(score_err > score_ok) + 0.5 P(same bin)
    ok_below = np.cumsum(ok) - ok
    auroc = float(((er * ok_below).sum() + 0.5 * (er * ok).sum()) / max(er.sum() * ok.sum(), 1))
    # AURC: keep most certain first (ascending score); risk at each retained-bin boundary weighted by bin size
    c_cnt, c_err = np.cumsum(cnt), np.cumsum(er)
    keep = cnt > 0
    aurc = float((c_err[keep] / c_cnt[keep] * cnt[keep]).sum() / cnt.sum())
    return auroc, aurc, float(er.sum() / cnt.sum())


def boot_ci(values: np.ndarray) -> list[float]:
    return [round(float(np.mean(values)), 4), round(float(np.percentile(values, 2.5)), 4),
            round(float(np.percentile(values, 97.5)), 4)]


def command_report(args) -> None:
    import v4_ensemble_oof as e
    out_dir = OUT if args.family == "nocmr" else OUT / args.family
    rows = [json.loads(line) for line in open(out_dir / "patients.jsonl", encoding="utf-8")]
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(2026)
    report = {"pixel": {}, "patient": {}, "fits": json.loads((out_dir / "fits.json").read_text("utf-8"))}
    # patient Dice: single seeds from their OOF scores (+L2 per seed), ens3 from 5f
    dice = {}
    fam = args.family
    nf = pd.read_csv(V4 / "scar_filter" / f"{fam}_patient_dice.csv")
    for s in SEEDS:
        raw = pd.read_csv(V4 / f"cv_{fam}_s{s}" / "oof_scores.csv").set_index("case_id").dice_scar
        l2 = nf[(nf.method == f"{fam}+l2_A") & (nf.seed == s)].set_index("case_id").dice
        dice[f"s{s}"] = (raw, l2)
    ens = e.ensemble_table("ens3" if fam == "nocmr" else f"{fam}_ens3").set_index("case_id")
    dice["ens3"] = (ens.dice_scar, ens.dice_l2)
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]), ("MyoPS", ["MyoPS"]),
                             ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        for n in SYSTEMS:
            g = frame[(frame.system == n) & frame.dataset.isin(datasets)].reset_index(drop=True)
            if g.empty:
                continue
            P = len(g)
            weights = rng.multinomial(P, np.full(P, 1 / P), size=args.n_boot).astype(float)    # (B, P)
            block = {"n_patients": P}
            for label in ("raw", "temp", "iso"):
                B = np.stack([np.asarray(x) for x in g[f"cal_{label}"]])                      # (P, N_CAL, 3)
                point = ece_from(B.sum(0))
                boot = np.array([ece_from(np.tensordot(w, B, axes=1)) for w in weights])
                block[f"p_scar/{label}"] = {"ece": [round(point[0], 4)] + boot_ci(boot[:, 0])[1:],
                                            "mce": round(point[1], 4), "conf_minus_freq": [round(point[2], 4)] + boot_ci(boot[:, 2])[1:],
                                            "brier": round(float(g[f"brier_{label}"].sum() / g.n.sum()), 5),
                                            "nll": round(float(g[f"nll_{label}"].sum() / g.n.sum()), 5)}
            for label in ("raw", "iso"):
                B = np.stack([np.asarray(x) for x in g[f"calu_{label}"]])
                point = ece_from(B.sum(0))
                boot = np.array([ece_from(np.tensordot(w, B, axes=1)) for w in weights])
                block[f"u_as_error_prob/{label}"] = {"ece": [round(point[0], 4)] + boot_ci(boot[:, 0])[1:],
                                                     "conf_minus_freq": [round(point[2], 4)] + boot_ci(boot[:, 2])[1:]}
            for label in ("u", "conf"):
                H = np.stack([np.asarray(x) for x in g[f"hist_{label}"]])                     # (P, N_U, 2)
                point = auroc_aurc(H.sum(0))
                boot = np.array([auroc_aurc(np.tensordot(w, H, axes=1)) for w in weights])
                block[f"rank_{label}"] = {"auroc": [round(point[0], 4)] + boot_ci(boot[:, 0])[1:],
                                          "aurc": [round(point[1], 4)] + boot_ci(boot[:, 1])[1:],
                                          "aurc_random": [round(point[2], 4)] + boot_ci(boot[:, 2])[1:],
                                          "aurc_minus_random": boot_ci(boot[:, 1] - boot[:, 2])}
            report["pixel"][f"{cohort}/{n}"] = block
            # patient level (labelled pool only)
            if cohort == "CMR-MULTI-LGE":
                continue
            raw, l2 = dice[n]
            g = g.assign(dice_raw=raw.loc[g.case_id].to_numpy(), dice_l2=l2.loc[g.case_id].to_numpy())
            path = g[g.pathological]
            rho, pval = stats.spearmanr(path.mean_u_pred_myo, path.dice_raw)
            pb = {"spearman_u_vs_dice_pathological": {"rho": round(float(rho), 3), "p": round(float(pval), 4),
                                                      "n": int(len(path))}}
            u = g.mean_u_pred_myo.to_numpy()
            for col in ("dice_raw", "dice_l2"):
                d = g[col].to_numpy()
                for q in (0.1, 0.2, 0.3):
                    def gain(idx):
                        uu, dd = u[idx], d[idx]
                        k = int(round(len(idx) * (1 - q)))
                        keep = np.argsort(uu, kind="stable")[:k]
                        return dd[keep].mean() - dd.mean()
                    point = gain(np.arange(P))
                    boot = np.array([gain(rng.integers(0, P, P)) for _ in range(args.n_boot)])
                    pb[f"{col}/refer_{int(q * 100)}%_gain"] = [round(float(point), 4)] + boot_ci(boot)[1:]
            report["patient"][f"{cohort}/{n}"] = pb
    atomic_write_json(report, out_dir / "report.json")
    print(json.dumps({k: v for k, v in report.items() if k != "fits"}, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("collect", "report"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--family", default="nocmr", help="CV run family cv_<family>_s<seed> (7c: edl)")
    args = parser.parse_args()
    {"collect": command_collect, "report": command_report}[args.command](args)


if __name__ == "__main__":
    main()
