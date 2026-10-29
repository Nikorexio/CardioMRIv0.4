"""Second opening of the frozen test sets: ``v4_ens15`` (5 folds x 3 seeds of ``cv_nocmr``), chosen on OOF (5f).

Pre-registration: JOURNAL.md, "второе открытие test — ансамбль 5 фолдов × 3 seed; ПРЕДРЕГИСТРАЦИЯ".

* detector v2 -- ensemble of the 5 fold CropNets + ``freq``; pad mode ``masked``;
* segmentation -- mean of the 15 cascades ``cv_nocmr_s{2026,2027,2028}/fold_{0..4}``, mean of their 15 validation
  thresholds, no TTA;
* filter -- L2 (A) on the 5 hand features, C and t chosen by ``scar_classifier.select`` on all EMIDEC + MyoPS OOF
  components of ``ens3`` (``outputs/v4/ensemble_oof/ens3``) and fitted on them.

The systems of the first opening (``v1_ens``, ``v4_s*``) are read from ``outputs/v4/test_open/patients.csv``,
not recomputed.

    python -I scripts/v4_open_test_ens.py run
    python -I scripts/v4_open_test_ens.py report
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.coupling import set_coupling  # noqa: E402
from cardiomri_gpu.datasets import set_pad_mode  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402
from v4_open_test import INVENTORY, bootstrap, cohorts, load_crop, number  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"
FIRST = V4 / "test_open"
OUT = V4 / "test_open_ens15"
SEEDS = (2026, 2027, 2028)
SYSTEM = "v4_ens15"


def system(config, device) -> dict:
    cascades, thresholds = [], []
    for seed in SEEDS:
        run = V4 / f"cv_nocmr_s{seed}"
        for fold in range(5):
            nets = load_fold(run, fold, config, device)
            cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
            thresholds.append(json.loads((run / f"fold_{fold}" / "thresholds.json").read_text("utf-8")))
    mean = {k: float(np.mean([t[k] for t in thresholds])) for k in ("myo", "scar")}
    detector = [load_crop(V4 / "detector" / f"fold_{k}" / "crop.pt", config, device) for k in range(5)]
    return {"cascades": cascades, "thresholds": mean, "detector": detector}


def fitted_filter():
    sc.COLUMNS = list(FEATURES)
    folder = V4 / "ensemble_oof" / "ens3"
    comps = pd.read_csv(folder / "components_oof.csv")
    patients = pd.read_csv(folder / "patients_oof.csv")
    comps = comps[comps.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    patients = patients[patients.dataset.isin(["EMIDEC", "MyoPS"])].reset_index(drop=True)
    assert len(patients) == 105
    choice, _ = sc.select("l2_A", comps, patients)
    return comps, choice


def command_run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    set_pad_mode("masked")
    set_coupling("standard")
    config = load_config(ROOT / "configs/joint_physical.yaml")
    device = torch.device(args.device)
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}
    spec = system(config, device)
    train_comps, choice = fitted_filter()
    patients, components = [], []
    started = time.perf_counter()
    for cohort, records in cohorts().items():
        for record in records:
            with torch.no_grad():
                patient, rows, masks = describe_case(record, {"crop": spec["detector"]}, spec["thresholds"],
                                                     geometry, device, cascades=spec["cascades"],
                                                     return_masks=True)
            comp = pd.DataFrame(rows)
            keep = (sc.fit_predict("l2", train_comps, comp, choice["C"]) >= choice["t"]
                    if len(comp) else np.zeros(0, bool))
            kept = [int(c) for c, k in zip(comp.get("component", []), keep) if k]
            raw_scar = masks["labels"] > 0
            scar = np.isin(masks["labels"], kept)
            spacing = tuple(float(s) for s in masks["spacing"])
            unit = spacing[0] * spacing[1] * spacing[2]
            gt = masks["gt_scar"]
            as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
            row = {**patient, "system": SYSTEM, "cohort": cohort,
                   "scar_ml_pred": float(scar.sum() * unit / 1000.0),
                   "scar_ml_gt": float(gt.sum() * unit / 1000.0),
                   "myo_ml_pred": float(masks["myocardium"].sum() * unit / 1000.0),
                   "dice_scar": mask_dice(as_t(scar), as_t(gt)),
                   "dice_scar_raw": mask_dice(as_t(raw_scar), as_t(gt)),
                   "hd95_scar": (mask_hd95(as_t(scar), as_t(gt), spacing)
                                 if gt.any() and scar.any() else float("nan")),
                   "scar_pred_nonempty": bool(scar.any()), "scar_pred_nonempty_raw": bool(raw_scar.any()),
                   "n_components": len(comp), "n_kept": int(keep.sum())}
            myo = masks["myocardium"]
            if myo.any():
                ys, xs, _ = np.nonzero(myo)
                reach = max(np.abs(ys - patient["roi_centre_y"]).max() * spacing[0],
                            np.abs(xs - patient["roi_centre_x"]).max() * spacing[1])
                row["myo_reach_mm"] = float(reach)
                row["roi_contains_myo"] = bool(reach <= 70.0 - 5.0)
            patients.append(row)
            components.extend({**r, "system": SYSTEM, "cohort": cohort, "kept": bool(k)}
                              for r, k in zip(rows, keep))
        print(f"{cohort}: {time.perf_counter() - started:.0f} s", flush=True)
    pd.DataFrame(patients).to_csv(OUT / "patients.csv", index=False)
    pd.DataFrame(components).to_csv(OUT / "components.csv", index=False)
    (OUT / "filter.json").write_text(json.dumps({"C": choice["C"], "t": choice["t"],
                                                 "thresholds": spec["thresholds"]}, indent=2), encoding="utf-8")


def raw_scar_first(first_p: pd.DataFrame, first_c: pd.DataFrame) -> pd.Series:
    """Unfiltered scar Dice of the first-opening systems, from all their components."""
    out = []
    for (system, cohort), g in first_p.groupby(["system", "cohort"]):
        c = first_c[(first_c.system == system) & (first_c.cohort == cohort)].reset_index(drop=True)
        g = g.reset_index(drop=True)
        values = patient_dice(c, g, np.ones(len(c), bool))
        out.append(pd.Series(values, index=pd.MultiIndex.from_arrays(
            [g.system, g.cohort, g.case_id], names=["system", "cohort", "case_id"])))
    return pd.concat(out)


def command_report(args) -> None:
    first = pd.read_csv(FIRST / "patients.csv")
    first_c = pd.read_csv(FIRST / "components.csv")
    first = first.join(raw_scar_first(first, first_c).rename("dice_scar_raw"),
                       on=["system", "cohort", "case_id"])
    first["scar_pred_nonempty_raw"] = first.n_components > 0
    new = pd.read_csv(OUT / "patients.csv")
    p = pd.concat([first, new], ignore_index=True)
    report: dict = {"labelled": {}, "paired": {}, "label_free": {}}
    labelled = p[p.cohort.isin(["emidec_test", "cmr_test", "karim"])]
    for (cohort, system), g in labelled.groupby(["cohort", "system"]):
        path, normal = g[g.has_true_scar], g[~g.has_true_scar]
        block = {"n": int(len(g)), "dice_myo": round(g.dice_myo.mean(), 4), "hd95_myo": round(g.hd95_myo.mean(), 3),
                 "dice_scar_path": round(path.dice_scar.mean(), 4) if len(path) else None,
                 "dice_scar_path_raw": round(path.dice_scar_raw.mean(), 4) if len(path) else None,
                 "hd95_scar_path": round(path.hd95_scar.mean(), 2) if len(path) else None}
        if cohort != "karim":
            block.update(dice_scar_all=round(g.dice_scar.mean(), 4),
                         fp_normals=f"{int(normal.scar_pred_nonempty.sum())}/{len(normal)}",
                         fp_normals_raw=f"{int(normal.scar_pred_nonempty_raw.sum())}/{len(normal)}",
                         lost_pathological=int((path.dice_scar < 1e-6).sum()))
        report["labelled"][f"{cohort}/{system}"] = block
    for cohort in ("emidec_test", "cmr_test", "karim"):
        g = labelled[labelled.cohort == cohort].pivot_table(
            index=["case_id", "has_true_scar"], columns="system",
            values=["dice_myo", "hd95_myo", "dice_scar", "dice_scar_raw"])
        path = g.index.get_level_values("has_true_scar")
        for reference in ("v1_ens", "v1_ens+det2", "v4_s2026"):
            if ("dice_myo", reference) not in g.columns:
                continue
            for metric in ("dice_myo", "hd95_myo", "dice_scar", "dice_scar_raw"):
                # myocardium: all patients; filtered scar: all (Karim: scar labelled patients only);
                # unfiltered scar: pathological patients
                only_path = metric == "dice_scar_raw" or (metric == "dice_scar" and cohort == "karim")
                sub = g[path] if only_path else g
                d = (sub[(metric, SYSTEM)] - sub[(metric, reference)]).to_numpy(float)
                label = {"dice_scar": "dice_scar_all_filtered" if cohort != "karim" else "dice_scar_path_filtered",
                         "dice_scar_raw": "dice_scar_path_raw"}.get(metric, metric)
                report["paired"][f"{cohort}/{label}/{SYSTEM}-{reference}"] = bootstrap(d)
        if cohort != "karim":
            d = g[path][("dice_scar", SYSTEM)] - g[path][("dice_scar", "v1_ens")]
            report["paired"][f"{cohort}/dice_scar_path_filtered/{SYSTEM}-v1_ens"] = bootstrap(d.to_numpy(float))
    inventory = pd.read_csv(INVENTORY, low_memory=False).set_index("case_id")
    unl = p[(p.cohort == "emidec_unl") & (p.system == SYSTEM)]
    report["label_free"]["roi_contains_myo"] = f"{int(unl.roi_contains_myo.sum())}/{len(unl)}"
    from scipy import stats

    def clinical(frame: pd.DataFrame, volume: str) -> dict:
        frame = frame.join(inventory[["clin_troponin", "clin_fevg", "clin_ecg_st"]], on="case_id")
        res = {}
        for column in ("clin_troponin", "clin_fevg", "clin_ecg_st"):
            y = (frame[column].astype(str).str.strip().str.upper().map({"Y": 1.0, "N": 0.0})
                 if column == "clin_ecg_st" else frame[column].map(number)).to_numpy(float)
            x = frame[volume].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pval = stats.spearmanr(x[ok], y[ok])
            res[column] = {"rho": round(float(rho), 3), "p": round(float(pval), 4), "n": int(ok.sum())}
        return res
    report["label_free"]["clinical/emidec_unl/pred_scar_ml"] = clinical(unl, "scar_ml_pred")
    test = p[(p.cohort == "emidec_test") & (p.system == SYSTEM)]
    report["label_free"]["clinical/emidec_test/pred_scar_ml"] = clinical(test, "scar_ml_pred")
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"run": command_run, "report": command_report}[args.command](args)


if __name__ == "__main__":
    main()
