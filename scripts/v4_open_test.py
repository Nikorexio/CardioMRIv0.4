"""Open the frozen test sets once (after stage 4) and run the external checks.

Pre-registration: JOURNAL.md, "открытие test после этапа 4 — ПРЕДРЕГИСТРАЦИЯ протокола".

Systems
* ``v4_sS``    -- 5-fold detector v2 ensemble + ``freq``, 5-fold cascade ensemble of run seed S (mean fold
                  thresholds), pad mode ``masked``; scar filter chosen in stage 4
                  (``outputs/v4/scar_filter/decision.json``), fitted on all OOF components of that run.
* ``v1_ens``   -- v0.3.2 main configuration as is (v1 fold detectors, ``cv_freq`` cascades, pad ``zeros``,
                  L2 (A) C = 10, t = 0.65 fitted on ``main_ens`` OOF components).
* ``v1_ens+det2`` -- v1_ens with the ROI centre from detector v2 (CMR-MULTI test and Karim only).

Cohorts: EMIDEC test 20, CMR-MULTI test 10, Karim 15 (external), EMIDEC-UNL 50 (external, unlabelled).

    python -I scripts/v4_open_test.py run        # GPU: predictions, components, masks-derived metrics
    python -I scripts/v4_open_test.py report     # tables, paired comparisons, label-free checks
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cardiomri_gpu import paths  # noqa: E402

import scar_classifier as sc  # noqa: E402
from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.datasets import CaseRecord, manifest_records, set_pad_mode  # noqa: E402
from cardiomri_gpu.determinism import RunContext  # noqa: E402
from cardiomri_gpu.inference import locate_heart  # noqa: E402
from cardiomri_gpu.metrics import dice as mask_dice, hd95 as mask_hd95  # noqa: E402
from cardiomri_gpu.models import CropNet, build_models  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402
from v4_scar_filter import dataset_zscore  # noqa: E402

MANIFEST = ROOT / "data/v4_manifest.csv"
OUT = ROOT / "outputs/v4/test_open"
V4 = ROOT / "outputs/v4"
V032 = paths.get("v032_root") / "outputs"
KARIM = paths.get("nnunet_work") / "external/karim"
INVENTORY = ROOT / "outputs/v4/inventory/inventory.csv"
SEEDS = (2026, 2027, 2028)


# --------------------------------------------------------------------------- #
def cohorts() -> dict[str, list[CaseRecord]]:
    test = manifest_records(MANIFEST, roles=("test",))
    karim = [CaseRecord(p.name.replace(".nii.gz", ""), KARIM / "images" / p.name, p, "external",
                        "CLASSES") for p in sorted((KARIM / "labels").glob("*.nii.gz"))]
    unl = manifest_records(MANIFEST, roles=("external_unlabelled",))
    unl = [CaseRecord(r.case_id, r.image, Path(""), r.split, "EMIDEC") for r in unl]
    return {"emidec_test": [r for r in test if r.dataset == "EMIDEC"],
            "cmr_test": [r for r in test if r.dataset == "CMR-MULTI-LGE"],
            "karim": karim, "emidec_unl": unl}


def load_crop(path: Path, config, device) -> CropNet:
    net = CropNet(tuple(config.model.crop_channels))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def load_cascades(cv: Path, config, device):
    cascades, thresholds = [], []
    for fold in range(5):
        nets = build_models(config.model.channels, config.model.cbam_reduction,
                            config.model.num_classes, config.model.pde_steps,
                            config.model.crop_channels)
        for key in ("myo", "scar"):
            nets[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                                 map_location="cpu", weights_only=True))
            nets[key].to(device).eval()
        cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
        thresholds.append(json.loads((cv / f"fold_{fold}" / "thresholds.json").read_text("utf-8")))
    mean = {k: float(np.mean([t[k] for t in thresholds])) for k in ("myo", "scar")}
    return cascades, mean


def systems(config, device) -> dict:
    decision = json.loads((V4 / "scar_filter" / "decision.json").read_text(encoding="utf-8"))
    v2 = [load_crop(V4 / "detector" / f"fold_{k}" / "crop.pt", config, device) for k in range(5)]
    v1_det = [load_crop(V032 / "cv" / f"fold_{k}" / "models" / "crop.pt", config, device)
              for k in range(5)]
    out = {}
    run_dir = {"base": "cv_base", "hnm": "cv_hnm16"}[decision["variant"]]
    for seed in SEEDS:
        cascades, thresholds = load_cascades(V4 / f"{run_dir}_s{seed}", config, device)
        out[f"v4_s{seed}"] = {"pad": "masked", "detector": v2, "cascades": cascades,
                              "thresholds": thresholds, "filter": ("v4", decision, seed)}
    cascades, thresholds = load_cascades(V032 / "cv_freq", config, device)
    out["v1_ens"] = {"pad": "zeros", "detector": v1_det, "cascades": cascades,
                     "thresholds": thresholds, "filter": ("v1",)}
    out["v1_ens+det2"] = {**out["v1_ens"], "centre_from": v2,
                          "cohorts": ("cmr_test", "karim")}
    return out


# --------------------------------------------------------------------------- #
def fitted_filter(spec):
    """(train components, train patients, method, C, t) of a system's scar filter."""
    sc.COLUMNS = list(FEATURES)
    if spec[0] == "v1":
        comps = pd.read_csv(V032 / "main_ens" / "components_oof.csv")
        choice = json.loads((V032 / "main_ens" / "final_choices.json").read_text())["l2_A"]
        return comps, "l2_A", choice["C"], choice["t"]
    _, decision, seed = spec
    folder = V4 / "scar_filter" / f"{decision['variant']}_s{seed}"
    comps = pd.read_csv(folder / "components_oof.csv")
    patients = pd.read_csv(folder / "patients_oof.csv")
    method = decision["method"]
    train = dataset_zscore(comps)[0] if method == "l2_A_ds" else comps
    choice, _ = sc.select("l2_A", train, patients)
    return comps, method, choice["C"], choice["t"]


def apply_filter(fit, test: pd.DataFrame) -> np.ndarray:
    comps, method, C, t = fit
    if test.empty:
        return np.zeros(0, bool)
    if method == "l2_A_ds":
        # sets unseen in training (Karim) fall back to pooled statistics -- stated in the report
        known = test.dataset.isin(comps.dataset.unique())
        train_z, test_z = dataset_zscore(comps, test.assign(
            dataset=test.dataset.replace({"EMIDEC-UNL": "EMIDEC"})))
        if (~known).any():
            pooled_z = (test[list(FEATURES)] - comps[list(FEATURES)].mean()) / comps[list(FEATURES)].std()
            test_z.loc[~known, list(FEATURES)] = pooled_z[~known]
        return sc.fit_predict("l2", train_z, test_z, C) >= t
    return sc.fit_predict("l2", comps, test, C) >= t


def command_run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "configs/joint_physical.yaml")
    context = RunContext.create(args.device, config.seed, config.precision, False)
    device = context.device
    geometry = {"roi_extent_mm": 140.0, "roi_size": config.data.roi_size, "full_extent_mm": 360.0,
                "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}
    systems_ = systems(config, device)
    filters = {name: fitted_filter(spec["filter"]) for name, spec in systems_.items()}
    patients, components = [], []
    agreement = []
    started = time.perf_counter()
    for cohort, records in cohorts().items():
        for record in records:
            masks_by_system = {}
            for name, spec in systems_.items():
                if "cohorts" in spec and cohort not in spec["cohorts"]:
                    continue
                centre = None
                if "centre_from" in spec:
                    set_pad_mode("masked")
                    from cardiomri_gpu.datasets import load_case
                    image, _, spacing = load_case(record, device)
                    with torch.no_grad():
                        centre = locate_heart(image, spacing, spec["centre_from"], 360.0, 256, 0.5,
                                              geometry["percentile"], "freq")
                set_pad_mode(spec["pad"])
                with torch.no_grad():
                    patient, rows, masks = describe_case(
                        record, {"crop": spec["detector"]}, spec["thresholds"], geometry, device,
                        cascades=spec["cascades"], return_masks=True, centre=centre)
                comp = pd.DataFrame(rows)
                keep = apply_filter(filters[name], comp) if len(comp) else np.zeros(0, bool)
                kept_labels = [int(c) for c, k in zip(comp.get("component", []), keep) if k]
                scar = np.isin(masks["labels"], kept_labels)
                spacing = masks["spacing"]
                unit = spacing[0] * spacing[1] * spacing[2]
                gt_scar = masks["gt_scar"]
                as_t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
                row = {**patient, "system": name, "cohort": cohort,
                       "scar_ml_pred": float(scar.sum() * unit / 1000.0),
                       "scar_ml_gt": float(gt_scar.sum() * unit / 1000.0),
                       "myo_ml_pred": float(masks["myocardium"].sum() * unit / 1000.0),
                       "dice_scar": mask_dice(as_t(scar), as_t(gt_scar)),
                       "hd95_scar": (mask_hd95(as_t(scar), as_t(gt_scar), tuple(spacing))
                                     if gt_scar.any() and scar.any() else float("nan")),
                       "scar_pred_nonempty": bool(scar.any()),
                       "n_components": len(comp), "n_kept": int(keep.sum())}
                # (a) ROI containment: predicted myocardium within the 140-mm window, 5-mm margin
                myo = masks["myocardium"]
                if myo.any():
                    ys, xs, _ = np.nonzero(myo)
                    reach = max(np.abs(ys - patient["roi_centre_y"]).max() * spacing[0],
                                np.abs(xs - patient["roi_centre_x"]).max() * spacing[1])
                    row["myo_reach_mm"] = float(reach)
                    row["roi_contains_myo"] = bool(reach <= 70.0 - 5.0)
                patients.append(row)
                components.extend({**r, "system": name, "cohort": cohort, "kept": bool(k)}
                                  for r, k in zip(rows, keep))
                masks_by_system[name] = (myo, scar)
            if "v4_s2026" in masks_by_system and "v1_ens" in masks_by_system:
                (m4, s4), (m1, s1) = masks_by_system["v4_s2026"], masks_by_system["v1_ens"]
                agreement.append({"cohort": cohort, "case_id": record.case_id,
                                  "myo_dice_v4_v1": mask_dice(torch.from_numpy(m4), torch.from_numpy(m1)),
                                  "scar_dice_v4_v1": mask_dice(torch.from_numpy(s4), torch.from_numpy(s1))})
        print(f"{cohort}: {time.perf_counter() - started:.0f} s", flush=True)
    set_pad_mode("zeros")
    pd.DataFrame(patients).to_csv(OUT / "patients.csv", index=False)
    pd.DataFrame(components).to_csv(OUT / "components.csv", index=False)
    pd.DataFrame(agreement).to_csv(OUT / "agreement_v4_v1.csv", index=False)


# --------------------------------------------------------------------------- #
def bootstrap(diff: np.ndarray, n: int = 10_000, seed: int = 2026) -> list[float]:
    diff = diff[np.isfinite(diff)]
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def number(value) -> float:
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        return float("nan")


def command_report(args) -> None:
    p = pd.read_csv(OUT / "patients.csv")
    report: dict = {"labelled": {}, "paired": {}, "label_free": {}}
    labelled = p[p.cohort.isin(["emidec_test", "cmr_test", "karim"])].copy()
    # Karim: scar is labelled for 5 patients only -> scar metrics on those (has_true_scar)
    for (cohort, system), g in labelled.groupby(["cohort", "system"]):
        path = g[g.has_true_scar]
        normal = g[~g.has_true_scar]
        block = {"n": int(len(g)), "dice_myo": round(g.dice_myo.mean(), 4),
                 "hd95_myo": round(g.hd95_myo.mean(), 3),
                 "dice_scar_path": round(path.dice_scar.mean(), 4) if len(path) else None,
                 "hd95_scar_path": round(path.hd95_scar.mean(), 2) if len(path) else None}
        if cohort != "karim":
            block.update(dice_scar_all=round(g.dice_scar.mean(), 4),
                         fp_normals=f"{int(normal.scar_pred_nonempty.sum())}/{len(normal)}",
                         lost_pathological=int((path.dice_scar < 1e-6).sum()))
        report["labelled"][f"{cohort}/{system}"] = block
    # paired: v4_s2026 vs v1_ens (and v1_ens+det2 where present)
    for cohort in ("emidec_test", "cmr_test", "karim"):
        g = labelled[labelled.cohort == cohort].pivot_table(
            index=["case_id", "has_true_scar"], columns="system",
            values=["dice_myo", "hd95_myo", "dice_scar"])
        for reference in ("v1_ens", "v1_ens+det2"):
            if ("dice_myo", reference) not in g.columns:
                continue
            for metric in ("dice_myo", "hd95_myo", "dice_scar"):
                if cohort == "karim" and metric == "dice_scar":
                    sub = g[g.index.get_level_values("has_true_scar")]
                else:
                    sub = g
                d = (sub[(metric, "v4_s2026")] - sub[(metric, reference)]).to_numpy(float)
                report["paired"][f"{cohort}/{metric}/v4_s2026-{reference}"] = bootstrap(d)
    # seed spread on the test sets
    for cohort in ("emidec_test", "cmr_test"):
        g = labelled[(labelled.cohort == cohort) & labelled.system.str.startswith("v4_")]
        per = g.groupby("system").agg(dice_myo=("dice_myo", "mean"), dice_scar=("dice_scar", "mean"))
        report["labelled"][f"{cohort}/v4 seeds mean±sd"] = {
            "dice_myo": [round(per.dice_myo.mean(), 4), round(per.dice_myo.std(), 4)],
            "dice_scar_all": [round(per.dice_scar.mean(), 4), round(per.dice_scar.std(), 4)]}
    # label-free checks on EMIDEC-UNL (+ the same correlations on EMIDEC test as reference)
    inventory = pd.read_csv(INVENTORY, low_memory=False).set_index("case_id")
    unl = p[p.cohort == "emidec_unl"]
    for system, g in unl.groupby("system"):
        report["label_free"][f"roi_contains_myo/{system}"] = \
            f"{int(g.roi_contains_myo.sum())}/{len(g)}"
    agreement = pd.read_csv(OUT / "agreement_v4_v1.csv")
    report["label_free"]["agreement_v4_s2026_vs_v1_ens"] = agreement.groupby("cohort")[
        ["myo_dice_v4_v1", "scar_dice_v4_v1"]].median().round(4).to_dict(orient="index")

    def clinical(frame: pd.DataFrame, volume: str) -> dict:
        frame = frame.join(inventory[["clin_troponin", "clin_fevg", "clin_ecg_st"]], on="case_id")
        out = {}
        for column in ("clin_troponin", "clin_fevg"):
            x, y = frame[volume].to_numpy(float), frame[column].map(number).to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            rho, pval = stats.spearmanr(x[ok], y[ok])
            out[column] = {"rho": round(float(rho), 3), "p": round(float(pval), 4), "n": int(ok.sum())}
        st = frame.clin_ecg_st.astype(str).str.strip().str.upper().map({"Y": 1.0, "N": 0.0})
        x, y = frame[volume].to_numpy(float), st.to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        rho, pval = stats.spearmanr(x[ok], y[ok])
        out["clin_ecg_st"] = {"rho": round(float(rho), 3), "p": round(float(pval), 4), "n": int(ok.sum())}
        return out

    unl_ids = unl.assign(case_id=unl.case_id)
    for system in ("v4_s2026", "v1_ens"):
        g = unl_ids[unl_ids.system == system]
        report["label_free"][f"clinical/emidec_unl/{system}/pred_scar_ml"] = clinical(g, "scar_ml_pred")
        t = p[(p.cohort == "emidec_test") & (p.system == system)]
        report["label_free"][f"clinical/emidec_test/{system}/pred_scar_ml"] = clinical(t, "scar_ml_pred")
    t = p[(p.cohort == "emidec_test") & (p.system == "v1_ens")]
    report["label_free"]["clinical/emidec_test/GT_scar_ml"] = clinical(t, "scar_ml_gt")
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"run": command_run, "report": command_report}[args.command](args)


if __name__ == "__main__":
    main()
