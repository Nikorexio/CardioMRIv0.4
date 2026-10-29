"""Stage 11g: predict the expert's grey-zone inclusion from the image and the prediction; post-process without GT.

Pre-registration: JOURNAL.md, "11g — предсказуема ли доля серой зоны ...; ПРЕДРЕГИСТРАЦИЯ".

Everything for a test patient comes from its image and the ens3 OOF prediction (``error_audit/masks``, no filter):
remote = predicted myocardium > 10 mm from the predicted scar (outside it); z per slice (11g-0 rule); grey set
G = (pred. myocardium | pred. scar) within 10 mm of the predicted scar with 2 <= z < 5.  r_m = share of G in the
predicted scar; target r_e = share of G in the GT scar (training patients only).  Post-processing: inside G bring the
predicted share to r_hat (drop lowest-z / add highest-z pixels).  Outer folds = CV folds; training = pathological
patients of the other folds.  Variants: B1 mean r_e, B2 mean r_e per dataset, M ridge (alpha 1) on 6 standardised
features, O7p oracle (own r_e).  Output: ``outputs/v4/grey_predict/{patients.csv, report.json}``.

    python -I scripts/v4_grey_predict.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import load_case, manifest_records  # noqa: E402
from v4_cv import MANIFEST  # noqa: E402
from v4_grey_zone import MIN_GREY, MIN_REMOTE, REMOTE_MM, dice, match_inclusion, robust  # noqa: E402

V4 = ROOT / "outputs/v4"
OUT = V4 / "grey_predict"
FEATURES = ("myops", "log_volume", "median_z_scar", "r_model", "grey_per_scar", "mean_z_grey")
B, SEED, ALPHA = 10_000, 2026, 1.0


def describe(case_id: str, record):
    """Per-patient quantities computed from the prediction (and, for the target, the GT)."""
    image, _, spacing = load_case(record, "cpu")
    img = image.permute(1, 2, 0).numpy().astype(np.float64)
    sp = (float(spacing[0]), float(spacing[1]))
    m = np.load(V4 / "error_audit/masks" / f"{case_id}.npz")
    pred, myo, gt = m["labels"] > 0, m["myo"], m["gt"]
    out = {"pred": pred, "gt": gt, "grey": None, "z": None}
    if not pred.any():
        return out
    dist = np.full(img.shape, np.inf)
    remote_k = []
    for k in range(img.shape[2]):
        if pred[..., k].any():
            dist[..., k] = ndimage.distance_transform_edt(~pred[..., k], sampling=sp)
        remote_k.append(img[..., k][myo[..., k] & (dist[..., k] > REMOTE_MM) & ~pred[..., k]])
    pool = np.concatenate(remote_k)
    if len(pool) < MIN_REMOTE:
        pool = img[myo & ~pred]
    if len(pool) < MIN_REMOTE:
        return out
    mu_p, sd_p = robust(pool)
    z = np.zeros_like(img)
    for k in range(img.shape[2]):
        mu, sd = robust(remote_k[k]) if len(remote_k[k]) >= MIN_REMOTE else (mu_p, sd_p)
        z[..., k] = (img[..., k] - mu) / sd
    grey = (myo | pred) & (dist <= REMOTE_MM) & (z >= 2) & (z < 5)
    if grey.sum() < MIN_GREY:
        return out
    voxel = sp[0] * sp[1]
    out.update(grey=grey, z=z, r_model=float(pred[grey].mean()), r_expert=float(gt[grey].mean()),
               log_volume=float(np.log(pred.sum() * voxel + 1.0)), median_z_scar=float(np.median(z[pred])),
               grey_per_scar=float(grey.sum() / pred.sum()), mean_z_grey=float(z[grey].mean()))
    return out


def main() -> None:
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS"))}
    fold_of = {}
    for fold in range(5):
        split = json.loads((V4 / "cv_nocmr_s2026" / f"fold_{fold}" / "split.json").read_text("utf-8"))
        fold_of.update({c: fold for c in split["heldout"] if c in index})
    cases = {}
    for case_id in sorted(fold_of):
        d = describe(case_id, index[case_id])
        d.update(case_id=case_id, dataset=index[case_id].dataset, fold=fold_of[case_id],
                 pathological=bool(index[case_id].has_scar), myops=float(index[case_id].dataset == "MyoPS"))
        cases[case_id] = d
    usable = [c for c, d in cases.items() if d["grey"] is not None]
    print(f"{len(cases)} patients, {len(usable)} with a grey set", flush=True)
    rows = []
    for fold in range(5):
        train = [cases[c] for c in usable if cases[c]["fold"] != fold and cases[c]["pathological"]]
        x = np.array([[t[f] for f in FEATURES] for t in train])
        y = np.array([t["r_expert"] for t in train])
        mean, sd = x.mean(0), x.std(0) + 1e-9
        xs = (x - mean) / sd
        coef = np.linalg.solve(xs.T @ xs + ALPHA * np.eye(len(FEATURES)), xs.T @ (y - y.mean()))
        by_ds = {ds: float(np.mean([t["r_expert"] for t in train if t["dataset"] == ds])) for ds in ("EMIDEC", "MyoPS")}
        for c in [c for c in cases if cases[c]["fold"] == fold]:
            d = cases[c]
            row = {"case_id": c, "dataset": d["dataset"], "fold": fold, "pathological": d["pathological"],
                   "base": dice(d["pred"], d["gt"]), "pred_vox": int(d["pred"].sum())}
            if d["grey"] is None:
                for v in ("B1", "B2", "M", "O7p"):
                    row[v], row[f"{v}_vox"] = row["base"], row["pred_vox"]
                rows.append(row)
                continue
            feats = (np.array([d[f] for f in FEATURES]) - mean) / sd
            targets = {"B1": float(y.mean()), "B2": by_ds[d["dataset"]],
                       "M": float(np.clip(y.mean() + feats @ coef, 0.0, 1.0)), "O7p": d["r_expert"]}
            row.update(r_model=d["r_model"], r_expert=d["r_expert"], r_hat_M=targets["M"])
            for v, target in targets.items():
                adjusted = match_inclusion(d["pred"], d["grey"], d["z"], target)
                row[v], row[f"{v}_vox"] = dice(adjusted, d["gt"]), int(adjusted.sum())
            rows.append(row)
        print(f"fold {fold}: coef {np.round(coef, 3).tolist()}", flush=True)
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)

    def ci(diff) -> list[float]:
        diff = np.asarray(diff, float)
        boots = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
        return [round(float(diff.mean()), 4), round(float(np.percentile(boots, 2.5)), 4),
                round(float(np.percentile(boots, 97.5)), 4)]

    path = frame[frame.pathological]
    normals = frame[~frame.pathological]
    report = {"n_pathological": int(len(path)), "n_with_grey": int(path.r_expert.notna().sum()),
              "dice_base": round(float(path.base.mean()), 4),
              "M_vs_base": ci(path.M - path.base), "M_vs_B2": ci(path.M - path.B2),
              "B1_vs_base": ci(path.B1 - path.base), "B2_vs_base": ci(path.B2 - path.base),
              "O7p_vs_base": ci(path.O7p - path.base),
              "by_dataset": {ds: {v: ci(g[v] - g.base) for v in ("M", "B2", "O7p")} for ds, g in path.groupby("dataset")}}
    report["useful"] = bool(report["M_vs_base"][1] > 0)
    ok = path.dropna(subset=["r_expert"])
    report["r_hat_quality"] = {"spearman_M_vs_expert": round(float(spearmanr(ok.r_hat_M, ok.r_expert).statistic), 3),
                               "spearman_model_vs_expert": round(float(spearmanr(ok.r_model, ok.r_expert).statistic), 3),
                               "mae_M": round(float((ok.r_hat_M - ok.r_expert).abs().mean()), 3),
                               "mae_model": round(float((ok.r_model - ok.r_expert).abs().mean()), 3)}
    report["normals"] = {"n": int(len(normals)),
                         "with_pred_scar_base": int((normals.pred_vox > 0).sum()),
                         "added_vox_M": int((normals.M_vox - normals.pred_vox).clip(lower=0).sum()),
                         "removed_vox_M": int((normals.pred_vox - normals.M_vox).clip(lower=0).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "patients.csv", index=False)
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
