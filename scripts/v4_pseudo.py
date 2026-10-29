"""Stage 5d (PLAN.md): pseudo-labels for the declared unlabelled pool, selected by the calibrated
Dirichlet uncertainty u = K/S of the teacher.

Pre-registration: JOURNAL.md, "этап 5d — полуобучение с псевдометками по u; ПРЕДРЕГИСТРАЦИЯ".

``pool``      writes ``data/v4_unlabelled_5d.csv`` -- the declared pool (a): MyoPS test20 DE (20) + CMR-MULTI
              LGE TST (13, manifest role ``reserve_unlabelled``).  No label of these images is read.
``generate``  per fold k of ``cv_nocmr_s<S>`` (the teacher; never saw fold k):
              * calibration on the teacher's inner validation (11 patients, not trained on, not scored):
                per predicted class an isotonic (non-increasing) map u -> P(class correct), fitted on 200
                quantile bins of u; tau_c = largest u whose calibrated accuracy is >= 0.95 (fixed in advance);
              * descriptive check of that map on the fold's held-out EMIDEC + MyoPS patients (ECE);
              * the teacher labels the 33 images on the ROI grid (detector v2 of fold k):
                ``pseudo_u``   = argmax where u <= tau_(argmax), IGNORE elsewhere;
                ``pseudo_all`` = argmax everywhere (plain self-training control).

    python -I scripts/v4_pseudo.py pool
    python -I scripts/v4_pseudo.py generate --train-seed 2026
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cardiomri_gpu import paths  # noqa: E402

from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import (CaseRecord, class_target, load_case, manifest_records,  # noqa: E402
                                    set_pad_mode, window_scale)
from cardiomri_gpu.geometry import centred_window, resample  # noqa: E402
from cardiomri_gpu.inference import locate_heart, scar_pass  # noqa: E402
from cardiomri_gpu.losses import IGNORE_INDEX  # noqa: E402
from cardiomri_gpu.nifti import read_nifti  # noqa: E402
from v4_cv import LGE, MANIFEST, PAD_MODE, ROI_RULE, detector  # noqa: E402
from v4_nested_thresholds import load_cascade  # noqa: E402

POOL_CSV = ROOT / "data/v4_unlabelled_5d.csv"
MYOPS_TEST = paths.get("data_root") / "MyoPS 2020 Dataset/test20"
OUT = ROOT / "outputs/v4/pseudo"
TARGET_ACCURACY = 0.95
N_BINS = 200
CLASSES = ("outside", "myocardium", "scar")


def command_pool(args) -> None:
    rows = [{"case_id": f"MyoPS_T{p.name.split('_')[2]}", "dataset": "MyoPS", "image": str(p),
             "source": "MyoPS 2020 test20 (DE)"}
            for p in sorted(MYOPS_TEST.glob("myops_test_*_DE.nii.gz"))]
    rows += [{"case_id": r.case_id, "dataset": r.dataset, "image": str(r.image),
              "source": "CMR-MULTI LGE SAX_TST (manifest reserve_unlabelled)"}
             for r in manifest_records(MANIFEST, roles=("reserve_unlabelled",), datasets=("CMR-MULTI-LGE",))]
    assert len(rows) == 33, len(rows)
    forbidden = {str(r.image) for r in manifest_records(MANIFEST) if r.split in ("test", "external",
                                                                               "external_unlabelled", "cv")}
    assert not forbidden & {r["image"] for r in rows}, "pool overlaps labelled / test / external images"
    with open(POOL_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} images -> {POOL_CSV}")


def pool_records() -> list[CaseRecord]:
    with open(POOL_CSV, newline="", encoding="utf-8") as handle:
        return [CaseRecord(r["case_id"], paths.expand(r["image"]), Path(""), "unlabelled_5d", r["dataset"])
                for r in csv.DictReader(handle)]


@torch.no_grad()
def teacher_roi(image, spacing, models, geometry):
    """ROI of the inference path (detector centre) and the teacher's outputs on it."""
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    centre = locate_heart(image, spacing, models["crop"], geometry["full_extent_mm"], geometry["full_size"],
                          0.5, geometry["percentile"], ROI_RULE)
    window = centred_window(centre[0], centre[1], spacing[:2], geometry["roi_extent_mm"],
                            geometry["roi_size"])
    roi = window_scale(image, window, geometry["percentile"]).unsqueeze(1)
    myo_prob = torch.softmax(models["myo"].eval()(roi).float(), dim=1)[:, 1:2]
    out = scar_pass(models["scar"], roi, myo_prob, window.pitch_mm, "myosegnet")
    probs = out["probs"].float()
    return {"roi": roi, "window": window, "pred": probs.argmax(dim=1),
            "confidence": probs.max(dim=1).values, "u": out["uncertainty"].float()[:, 0]}


def labelled_pixels(records, models, geometry, device):
    """(u, confidence, predicted class, correct) of every ROI pixel of labelled patients."""
    parts = {k: [] for k in ("u", "confidence", "pred", "correct")}
    for record in records:
        image, label, spacing = load_case(record, device)
        t = teacher_roi(image, spacing, models, geometry)
        truth = resample(class_target(label, record.dataset).float(), t["window"], nearest=True).long()
        parts["u"].append(t["u"].flatten().cpu())
        parts["confidence"].append(t["confidence"].flatten().cpu())
        parts["pred"].append(t["pred"].flatten().cpu())
        parts["correct"].append((t["pred"] == truth).flatten().cpu())
    return {k: torch.cat(v).numpy() for k, v in parts.items()}


def fit_calibration(pixels) -> dict:
    """Per predicted class: isotonic u -> accuracy on quantile bins; tau = largest u with acc >= target."""
    result = {}
    for c, name in enumerate(CLASSES):
        sel = pixels["pred"] == c
        u, correct = pixels["u"][sel].astype(np.float64), pixels["correct"][sel].astype(np.float64)
        if len(u) == 0:
            result[name] = {"n_pixels": 0, "tau": -1.0}
            continue
        edges = np.unique(np.quantile(u, np.linspace(0, 1, N_BINS + 1)))
        index = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, len(edges) - 2)
        count = np.bincount(index, minlength=len(edges) - 1).astype(np.float64)
        hits = np.bincount(index, weights=correct, minlength=len(edges) - 1)
        mean_u = np.bincount(index, weights=u, minlength=len(edges) - 1) / np.maximum(count, 1)
        keep = count > 0
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        iso.fit(mean_u[keep], hits[keep] / count[keep], sample_weight=count[keep])
        fitted = iso.predict(mean_u[keep])
        upper = edges[1:][keep]
        ok = fitted >= TARGET_ACCURACY
        # monotone map: the passing bins are a prefix in u; tau = upper edge of the last one
        tau = float(upper[ok].max()) if ok.any() else -1.0
        result[name] = {"n_pixels": int(sel.sum()), "accuracy": float(correct.mean()), "tau": tau,
                        "share_below_tau": float((u <= tau).mean()),
                        "accuracy_below_tau": float(correct[u <= tau].mean()) if (u <= tau).any() else None,
                        "iso_u": mean_u[keep].round(6).tolist(), "iso_acc": fitted.round(5).tolist()}
    return result


def calibration_error(pixels, calibration, n_bins: int = 15) -> dict:
    """ECE (equal-width bins) of the raw confidence and of the calibrated u -> accuracy map, per class."""
    out = {}
    for c, name in enumerate(CLASSES):
        sel = pixels["pred"] == c
        if not sel.any() or "iso_u" not in calibration[name]:
            continue
        correct = pixels["correct"][sel].astype(np.float64)
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        iso.fit(calibration[name]["iso_u"], calibration[name]["iso_acc"])
        tau = calibration[name]["tau"]
        u = pixels["u"][sel]
        row = {"n_pixels": int(sel.sum()), "accuracy": float(correct.mean()),
               "share_below_tau": float((u <= tau).mean()),
               "accuracy_below_tau": float(correct[u <= tau].mean()) if (u <= tau).any() else None}
        for label, predicted in (("raw_confidence", pixels["confidence"][sel].astype(np.float64)),
                                 ("calibrated_u", iso.predict(u.astype(np.float64)))):
            bins = np.clip((predicted * n_bins).astype(int), 0, n_bins - 1)
            ece = 0.0
            for b in np.unique(bins):
                m = bins == b
                ece += m.mean() * abs(predicted[m].mean() - correct[m].mean())
            row[f"ece_{label}"] = float(ece)
        out[name] = row
    return out


@torch.no_grad()
def pseudo_labels(records, models, geometry, calibration, device) -> dict:
    tau = torch.tensor([calibration[n]["tau"] for n in CLASSES], device=device)
    rois, targets_u, targets_all, case_index, kept = [], [], [], [], []
    spacing_rows, slices = [], []
    for i, record in enumerate(records):
        image, spacing = read_nifti(record.image)
        image = torch.from_numpy(np.ascontiguousarray(
            np.moveaxis(np.asarray(image, dtype=np.float32), -1, 0))).to(device)
        t = teacher_roi(image, spacing, models, geometry)
        pred = t["pred"]
        selected = t["u"] <= tau[pred]
        rois.append(t["roi"].cpu())
        targets_all.append(pred.to(torch.uint8).cpu())
        targets_u.append(torch.where(selected, pred, torch.full_like(pred, IGNORE_INDEX)).to(torch.uint8).cpu())
        case_index.append(torch.full((pred.shape[0],), i, dtype=torch.long))
        spacing_rows.append(torch.tensor([[t["window"].pitch_mm] * 2] * pred.shape[0]))
        slices.append(int(pred.shape[0]))
        kept.append({"case_id": record.case_id, "dataset": record.dataset, "slices": int(pred.shape[0]),
                     **{f"pred_{n}": int((pred == c).sum()) for c, n in enumerate(CLASSES)},
                     **{f"kept_{n}": int(((pred == c) & selected).sum()) for c, n in enumerate(CLASSES)}})
    return {"roi_image": torch.cat(rois).half(), "target_u": torch.cat(targets_u),
            "target_all": torch.cat(targets_all), "case_index": torch.cat(case_index),
            "roi_spacing": torch.cat(spacing_rows).float(), "case_ids": [r.case_id for r in records],
            "datasets": [r.dataset for r in records], "slices": slices, "kept": kept}


def command_generate(args) -> None:
    set_pad_mode(PAD_MODE)
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    device = torch.device(args.device)
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high)}
    teacher_run = ROOT / f"outputs/v4/cv_nocmr_s{args.train_seed}"
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    pool = pool_records()
    assert len(pool) == 33
    out = OUT / f"s{args.train_seed}"
    summary = {"teacher": str(teacher_run), "target_accuracy": TARGET_ACCURACY, "folds": {}}
    for fold in range(5):
        fold_out = out / f"fold_{fold}"
        fold_out.mkdir(parents=True, exist_ok=True)
        split = json.loads((teacher_run / f"fold_{fold}" / "split.json").read_text(encoding="utf-8"))
        models = {**load_cascade(teacher_run / f"fold_{fold}" / "models", config, device),
                  "crop": detector(fold, config, device)}
        calibration = fit_calibration(labelled_pixels([index[c] for c in split["val"]], models, geometry,
                                                      device))
        heldout = [index[c] for c in split["heldout"] if index[c].dataset in ("EMIDEC", "MyoPS")]
        check = calibration_error(labelled_pixels(heldout, models, geometry, device), calibration)
        pseudo = pseudo_labels(pool, models, geometry, calibration, device)
        torch.save({k: v for k, v in pseudo.items() if k != "kept"}, fold_out / "pseudo.pt")
        atomic_write_json({"calibration_on_validation": calibration, "check_on_heldout": check,
                           "kept": pseudo["kept"], "val": split["val"]}, fold_out / "calibration.json")
        kept = pseudo["kept"]
        share = {n: sum(k[f"kept_{n}"] for k in kept) / max(1, sum(k[f"pred_{n}"] for k in kept))
                 for n in CLASSES}
        summary["folds"][str(fold)] = {"tau": {n: calibration[n]["tau"] for n in CLASSES},
                                       "kept_share_unlabelled": share, "check_on_heldout": check}
        print(f"fold {fold}: tau " + ", ".join(f"{n}={calibration[n]['tau']:.4f}" for n in CLASSES)
              + " | kept " + ", ".join(f"{n}={share[n]:.3f}" for n in CLASSES)
              + " | heldout acc<=tau " + ", ".join(
                  f"{n}={check[n]['accuracy_below_tau']}" for n in CLASSES if n in check), flush=True)
    atomic_write_json(summary, out / "summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("pool", "generate"))
    parser.add_argument("--train-seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"pool": command_pool, "generate": command_generate}[args.command](args)


if __name__ == "__main__":
    main()
