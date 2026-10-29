"""nnU-Net 2D predictions scored with OUR metrics and compared with v1 (pre-registration:
JOURNAL 2026-10-11, "nnU-Net 2D на тех же фолдах").

    python scripts/nnunet_evaluate.py features --oof <results>/fold_{fold}/validation --test <dir>
    python scripts/nnunet_evaluate.py evaluate

* OOF: nnU-Net fold k validates on our held-out fold k, so ``fold_k/validation`` holds the
  out-of-fold predictions of exactly our 21 patients (``--npz`` must have been passed to
  ``nnUNetv2_train`` so that the probabilities are saved).
* EMIDEC test: ``nnUNetv2_predict -f 0 1 2 3 4 --save_probabilities`` (5-fold ensemble).
* Masks are nnU-Net's own segmentation (myocardium = labels {1, 2}, scar = label 2); the
  probabilities only give the component classifier its ``uncertainty`` feature: binary entropy
  of the scar-region sigmoid normalised by ln 2, averaged over the component.
* Everything downstream -- per-patient metrics, scar components, classifier L2 (procedure of
  REPORT §10.8), paired bootstrap against v1 -- is the code of ``scripts/cv_controls.py``; v1 is
  read from ``outputs/cv_controls/features/v1``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cardiomri_gpu import paths  # noqa: E402

import cv_controls as cc  # noqa: E402
from cardiomri_gpu.inference import VolumePrediction  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case, patient_dice  # noqa: E402

THRESHOLDS = {"myo": 0.5, "scar": 0.5}   # masks are binary already


def nnunet_prediction(directory: Path, case_id: str, shape, device) -> VolumePrediction:
    """nnU-Net output of one case in our (S, H, W) layout.

    Our volumes are (X, Y, Z) on disk and (Z, X, Y) in the pipeline; the export wrote them
    through SimpleITK, whose arrays are (z, y, x), so a transpose of the last two axes maps
    nnU-Net's arrays onto ours.
    """
    seg = sitk.GetArrayFromImage(sitk.ReadImage(str(directory / f"{case_id}.nii.gz")))
    seg = torch.from_numpy(np.ascontiguousarray(seg.transpose(0, 2, 1))).to(device)
    if tuple(seg.shape) != tuple(shape):
        raise SystemExit(f"{case_id}: nnU-Net shape {tuple(seg.shape)} != ours {tuple(shape)}")
    npz = directory / f"{case_id}.npz"
    if not npz.exists():
        raise SystemExit(f"{npz} missing: train with --npz / predict with --save_probabilities")
    probabilities = np.load(npz)["probabilities"]          # (regions, z, y, x), sigmoid
    scar_p = torch.from_numpy(np.ascontiguousarray(probabilities[-1].transpose(0, 2, 1))
                              ).float().to(device).clamp(1e-6, 1 - 1e-6)
    entropy = -(scar_p * scar_p.log() + (1 - scar_p) * (1 - scar_p).log()) / np.log(2.0)
    return VolumePrediction((seg >= 1).float(), (seg == 2).float(), entropy)


def command_features(args) -> None:
    config, context, source, geometry, index = cc.setup(args)
    out = Path(args.out)
    assignment = json.loads((source / "folds.json").read_text(encoding="utf-8"))
    crops = [cc.load_net(cc.fresh_models(config)["crop"], source / f"fold_{k}" / "models" / "crop.pt",
                         context.device) for k in range(assignment["n_folds"])]
    target = out / "features" / args.name
    target.mkdir(parents=True, exist_ok=True)

    def describe(case_id: str, directory: Path, fold: int) -> tuple[dict, list]:
        predictor = lambda image, spacing, centre: nnunet_prediction(  # noqa: E731
            directory, case_id, image.shape, context.device)
        # the detector still runs inside describe_case but its centre is not used
        patient, rows, masks = describe_case(index[case_id], {"crop": crops[max(fold, 0)]},
                                             THRESHOLDS, geometry, context.device,
                                             return_masks=True, predictor=predictor)
        return cc.patient_extras(patient, masks), [{**r, "fold": fold} for r in rows]

    tables = {"oof": ([], []), "test_ens": ([], [])}
    for fold in range(assignment["n_folds"]):
        split = json.loads((source / f"fold_{fold}" / "split.json").read_text("utf-8"))
        directory = Path(args.oof.format(fold=fold))
        for case_id in split["heldout_emidec"] + split["heldout_myops"]:
            patient, rows = describe(case_id, directory, fold)
            tables["oof"][0].append({**patient, "fold": fold})
            tables["oof"][1].extend(rows)
        print(f"fold {fold} OOF done", flush=True)
    if args.test:
        for case_id in assignment["emidec_test"]:
            patient, rows = describe(case_id, Path(args.test), -1)
            tables["test_ens"][0].append({**patient, "fold": -1})
            tables["test_ens"][1].extend(rows)
    for cohort, (patients, components) in tables.items():
        if not patients:
            continue
        pd.DataFrame(patients).to_csv(target / f"patients_{cohort}.csv", index=False)
        frame = pd.DataFrame(components)
        if frame.empty:
            frame = pd.DataFrame(columns=["case_id", "fold", "size_voxels", "overlap_voxels",
                                          "is_true", *FEATURES])
        frame.to_csv(target / f"components_{cohort}.csv", index=False)
    print("features written to", target)


def command_evaluate(args) -> None:
    out = Path(args.out)
    v1_dir = Path(args.v1_features)
    tables = {}
    for model, directory in (("v1", v1_dir), (args.name, out / "features" / args.name)):
        load = lambda name: pd.read_csv(directory / name)  # noqa: E731
        comps, patients = load("components_oof.csv"), load("patients_oof.csv")
        has_test = (directory / "patients_test_ens.csv").exists()
        tests = ({"test_ens": (load("components_test_ens.csv"), load("patients_test_ens.csv"))}
                 if has_test else {})
        fitted = cc.classifier(comps, patients, list(FEATURES), tests)
        oof = patients.set_index("case_id").copy()
        oof["dice_scar_raw"] = patient_dice(comps, patients, np.ones(len(comps), bool))
        oof["dice_scar_l2"] = patient_dice(comps, patients, fitted["oof_keep"])
        oof["scar_pred_l2"] = cc.scar_predicted(comps, patients, fitted["oof_keep"])
        block = {"oof": oof, "final": fitted["final"]}
        if has_test:
            test_comps, test_patients = tests["test_ens"]
            dice_l2, kept = fitted["test"]["test_ens"]
            test = test_patients.set_index("case_id").copy()
            test["dice_scar_raw"] = patient_dice(test_comps, test_patients,
                                                 np.ones(len(test_comps), bool))
            test["dice_scar_l2"] = dice_l2
            test["scar_pred_l2"] = cc.scar_predicted(test_comps, test_patients, kept)
            block["test"] = test
        tables[model] = block
    v1, other = tables["v1"], tables[args.name]
    o1, o2 = v1["oof"], other["oof"].loc[v1["oof"].index]
    path = o1.has_true_scar.to_numpy()
    levels = (0.95, 0.975)
    summary = {"preregistration": "JOURNAL 2026-10-11 nnU-Net", "model": args.name,
               "note": "nnU-Net trains on 84 patients per fold, v1 on 73 (+11 for thresholds)",
               "primary": {}, "describe": {}}
    for name, (a, b) in {"P1_dice_myo_oof105": (o1.dice_myo, o2.dice_myo),
                         "P2_dice_scar_path_raw_oof79": (o1.dice_scar_raw[path],
                                                         o2.dice_scar_raw[path])}.items():
        result = cc.paired(a.to_numpy(), b.to_numpy(), levels)
        summary["primary"][name] = {**result, "verdict95": cc.verdict(result["ci95.00"]),
                                    "verdict_bonferroni": cc.verdict(result["ci97.50"])}
    for model, block in tables.items():
        o = block["oof"]
        p, n = o[o.has_true_scar], o[~o.has_true_scar]
        entry = {"oof_dice_myo": round(o.dice_myo.mean(), 4),
                 "oof_hd95_myo": round(o.hd95_myo.mean(), 3),
                 "oof_dice_scar_path_raw": round(p.dice_scar_raw.mean(), 4),
                 "oof_hd95_scar_path_raw": round(p.hd95_scar_raw.mean(), 3),
                 "oof_dice_scar_all_l2": round(o.dice_scar_l2.mean(), 4),
                 "oof_fp_normals_raw": f"{int(n.scar_pred_raw.sum())}/{len(n)}",
                 "oof_fp_normals_l2": f"{int(n.scar_pred_l2.sum())}/{len(n)}",
                 "classifier_final": block["final"]}
        if "test" in block:
            t = block["test"]
            tp, tn = t[t.has_true_scar], t[~t.has_true_scar]
            entry.update({"test_ens_dice_myo": round(t.dice_myo.mean(), 4),
                          "test_ens_hd95_myo": round(t.hd95_myo.mean(), 3),
                          "test_ens_dice_scar_path_raw": round(tp.dice_scar_raw.mean(), 4),
                          "test_ens_dice_scar_all_l2": round(t.dice_scar_l2.mean(), 4),
                          "test_ens_fp_normals_l2": f"{int(tn.scar_pred_l2.sum())}/{len(tn)}"})
        summary["describe"][model] = entry
    if "test" in v1 and "test" in other:
        t1, t2 = v1["test"], other["test"].loc[v1["test"].index]
        tpath = t1.has_true_scar.to_numpy()
        summary["test_ens_delta"] = {
            "dice_myo": cc.paired(t1.dice_myo.to_numpy(), t2.dice_myo.to_numpy(), (0.95,)),
            "dice_scar_path_raw": cc.paired(t1.dice_scar_raw[tpath].to_numpy(),
                                            t2.dice_scar_raw[tpath].to_numpy(), (0.95,)),
            "dice_scar_all_l2": cc.paired(t1.dice_scar_l2.to_numpy(), t2.dice_scar_l2.to_numpy(),
                                          (0.95,))}
    (out / f"summary_{args.name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    entry = summary["describe"][args.name]
    target = ROOT / "outputs" / "versions" / args.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps({
        "version": args.name, "test_dice_myo": entry.get("test_ens_dice_myo"),
        "test_hd95_myo_mm": entry.get("test_ens_hd95_myo"),
        "test_dice_scar_pathological_raw": entry.get("test_ens_dice_scar_path_raw"),
        "test_dice_scar_all_l2": entry.get("test_ens_dice_scar_all_l2"),
        "test_false_scar_normals_l2": entry.get("test_ens_fp_normals_l2"),
        "oof_dice_myo": entry["oof_dice_myo"],
        "oof_dice_scar_pathological_raw": entry["oof_dice_scar_path_raw"],
        "oof_dice_scar_all_l2": entry["oof_dice_scar_all_l2"],
        "oof_false_scar_normals_l2": entry["oof_fp_normals_l2"],
        "source": str(out / f"summary_{args.name}.json")}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("features", "evaluate"))
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--source", default="outputs/cv_freq")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="nnunet_2d", help="model / variant name")
    parser.add_argument("--oof", default=(str(paths.get("nnunet_work")) + r"\nnUNet_results\Dataset501_CardioLGE"
                                          r"\nnUNetTrainer_250epochs__nnUNetPlans__2d\fold_{fold}"
                                          r"\validation"))
    parser.add_argument("--test", default=None, help="folder of the 5-fold test predictions")
    parser.add_argument("--out", default="outputs/nnunet_2d")
    parser.add_argument("--v1-features", default="outputs/cv_controls/features/v1")
    args = parser.parse_args()
    {"features": command_features, "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
