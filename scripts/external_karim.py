"""Zero-shot external validation on Karim et al. 2016 (LV infarct challenge data, KCL).

Pre-registration: JOURNAL.md, "2026-10-12 (внешняя проверка на наборе Karim et al. 2016)".

    python scripts/external_karim.py convert     # NRRD -> NIfTI, labels 0/1/2 (CPU, seconds)
    python scripts/external_karim.py nnunet      # nnU-Net 2d 5-fold ensemble on the 15 cases (GPU)
    python scripts/external_karim.py evaluate    # v1_ens, attention U-Net, nnU-Net (GPU, ~1 min)

Nothing is trained or tuned on this set.  Each model is used exactly as registered:
* v1_ens -- five fold CropNets + ``freq``, mean of the five fold cascades, mean fold thresholds,
  L2 component classifier fitted on v1's out-of-fold components;
* ctrl_attention2d -- the best control on OOF, five-fold ensemble, mean thresholds, its own L2;
* nnunet_2d -- nnU-Net 2d five-fold ensemble, no post-processing (+ L2 as a separate line).

Labels: myocardium = ``*_myo`` > 0 (15 cases), scar = ``*_de_infarct`` > 0 (only the 5 cases in
``training/``; MVO is excluded from scar in this set).  Converted volumes keep the NRRD geometry
(SimpleITK), labels are written in the training encoding (``decode_label(.., "CLASSES")``).
The data themselves stay where they are; converted copies go to ``--work``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cardiomri_gpu import paths  # noqa: E402

import cv_controls as cc  # noqa: E402
import nnunet_evaluate as ne  # noqa: E402
from cardiomri_gpu.datasets import load_case  # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_cascade, predict_controls  # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case  # noqa: E402

DATA = paths.get("data_root") / "karim_lv_scar"
NNUNET_BASE = paths.get("nnunet_work")


def cases(data: Path) -> list[dict]:
    found = []
    for image in sorted(data.rglob("*_de.nrrd"), key=lambda p: int(p.name[1:].split("_")[0])):
        stem = image.name[:-len("_de.nrrd")]
        infarct = image.with_name(f"{stem}_de_infarct.nrrd")
        found.append({"case_id": f"karim_{stem}", "image": image,
                      "myo": image.with_name(f"{stem}_myo.nrrd"),
                      "infarct": infarct if infarct.exists() else None})
    return found


def command_convert(args) -> None:
    work = Path(args.work)
    for sub in ("images", "labels", "nnunet_in"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    manifest = []
    for case in cases(Path(args.data)):
        image = sitk.Cast(sitk.ReadImage(str(case["image"])), sitk.sitkFloat32)
        myo = sitk.GetArrayFromImage(sitk.ReadImage(str(case["myo"]))) > 0
        label = myo.astype(np.uint8)
        if case["infarct"] is not None:
            infarct = sitk.GetArrayFromImage(sitk.ReadImage(str(case["infarct"]))) > 0
            if (infarct & ~myo).any():
                raise SystemExit(f"{case['case_id']}: scar outside the myocardium mask")
            label[infarct] = 2
        if label.shape != sitk.GetArrayFromImage(image).shape:
            raise SystemExit(f"{case['case_id']}: label and image shapes differ")
        written = sitk.GetImageFromArray(label)
        written.CopyInformation(image)
        sitk.WriteImage(image, str(work / "images" / f"{case['case_id']}.nii.gz"), True)
        sitk.WriteImage(image, str(work / "nnunet_in" / f"{case['case_id']}_0000.nii.gz"), True)
        sitk.WriteImage(written, str(work / "labels" / f"{case['case_id']}.nii.gz"), True)
        manifest.append({"case_id": case["case_id"], "source": str(case["image"]),
                         "scar_labelled": case["infarct"] is not None,
                         "size_xyz": list(image.GetSize()),
                         "spacing_xyz": [round(s, 4) for s in image.GetSpacing()],
                         "myo_voxels": int(myo.sum()), "scar_voxels": int((label == 2).sum())})
        print(manifest[-1], flush=True)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def command_nnunet(args) -> None:
    work = Path(args.work)
    env = dict(os.environ, nnUNet_raw=str(NNUNET_BASE / "nnUNet_raw"),
               nnUNet_preprocessed=str(NNUNET_BASE / "nnUNet_preprocessed"),
               nnUNet_results=str(NNUNET_BASE / "nnUNet_results"), nnUNet_compile="false",
               PYTHONIOENCODING="utf-8")
    subprocess.run([str(ROOT / ".venv" / "Scripts" / "nnUNetv2_predict.exe"),
                    "-i", str(work / "nnunet_in"), "-o", str(work / "nnunet_pred"),
                    "-d", "501", "-c", "2d", "-tr", "nnUNetTrainer_250epochs",
                    "-f", "0", "1", "2", "3", "4", "--save_probabilities"], check=True, env=env)


def myo_centre(label: torch.Tensor) -> tuple[float, float]:
    region = (label.round() >= 1).any(dim=0)
    ys, xs = torch.nonzero(region, as_tuple=True)
    return float(ys.min() + ys.max()) / 2.0, float(xs.min() + xs.max()) / 2.0


@torch.no_grad()
def command_evaluate(args) -> None:
    work, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {m["case_id"]: m for m in json.loads((work / "manifest.json").read_text("utf-8"))}
    setup_args = SimpleNamespace(config=args.config, device=args.device, source=args.source)
    config, context, source, geometry, _ = cc.setup(setup_args)
    device = context.device
    crops, cascades, v1_thr, attention, att_thr = [], [], [], [], []
    for fold in range(5):
        nets = cc.fresh_models(config)
        crops.append(cc.load_net(nets["crop"], source / f"fold_{fold}" / "models" / "crop.pt", device))
        cascades.append({k: cc.load_net(nets[k], source / f"fold_{fold}" / "models" / f"{k}.pt",
                                        device) for k in ("myo", "scar")})
        v1_thr.append(json.loads((source / f"fold_{fold}" / "thresholds.json").read_text("utf-8")))
        controls = Path(args.controls)
        attention.append(cc.load_net(nets["ba"], controls / f"fold_{fold}" / "models" / "ba.pt",
                                     device))
        att_thr.append(json.loads((controls / f"fold_{fold}" / "thresholds.json")
                                  .read_text("utf-8"))["ba"])
    mean_of = lambda ts: {k: float(np.mean([t[k] for t in ts])) for k in ("myo", "scar")}  # noqa: E731
    v1_t, att_t = mean_of(v1_thr), mean_of(att_thr)
    print("thresholds v1", v1_t, "attention", att_t, flush=True)

    models = {
        "v1_ens": lambda record: describe_case(
            record, {"crop": crops, **cascades[0]}, v1_t, geometry, device, cascades=cascades,
            return_masks=True),
        "ctrl_attention2d": lambda record: describe_case(
            record, {"crop": crops}, att_t, geometry, device, return_masks=True,
            predictor=lambda image, spacing, centre: predict_controls(
                image, spacing, attention, "ba", centre, geometry["roi_extent_mm"],
                geometry["roi_size"], geometry["percentile"])),
        "nnunet_2d": lambda record: describe_case(
            record, {"crop": crops[0]}, ne.THRESHOLDS, geometry, device, return_masks=True,
            predictor=lambda image, spacing, centre: ne.nnunet_prediction(
                work / "nnunet_pred", record.case_id, image.shape, device)),
    }
    oof_features = {"v1_ens": Path(args.controls) / "features" / "v1",
                    "ctrl_attention2d": Path(args.controls) / "features" / "ba",
                    "nnunet_2d": Path(args.nnunet_features)}
    patients_all, diagnostics = [], []
    for model, run in models.items():
        patients, components = [], []
        for case_id, meta in manifest.items():
            record = SimpleNamespace(case_id=case_id, dataset="CLASSES",
                                     image=work / "images" / f"{case_id}.nii.gz",
                                     label=work / "labels" / f"{case_id}.nii.gz")
            patient, rows, masks = run(record)
            patients.append({**cc.patient_extras(patient, masks), "fold": -1,
                             "scar_labelled": meta["scar_labelled"]})
            components.extend({**r, "fold": -1} for r in rows)
        patients = pd.DataFrame(patients)
        comps = pd.DataFrame(components) if components else pd.DataFrame(
            columns=["case_id", "fold", "size_voxels", "overlap_voxels", "is_true", *FEATURES])
        # the model's own L2 classifier, fitted on its out-of-fold components (no refit here)
        oof = oof_features[model]
        fitted = cc.classifier(pd.read_csv(oof / "components_oof.csv"),
                               pd.read_csv(oof / "patients_oof.csv"), list(FEATURES),
                               {"karim": (comps, patients)})
        dice_l2, kept = fitted["test"]["karim"]
        patients["dice_scar_raw"] = cc.patient_dice(comps, patients, np.ones(len(comps), bool))
        patients["dice_scar_l2"] = dice_l2
        patients["scar_pred_l2"] = cc.scar_predicted(comps, patients, kept)
        patients["model"] = model
        patients_all.append(patients)
        print(f"{model}: myo {patients.dice_myo.mean():.4f}, HD95 {patients.hd95_myo.mean():.2f}",
              flush=True)

    # detector and oracle-ROI diagnostics (v1 networks)
    for case_id in manifest:
        record = SimpleNamespace(case_id=case_id, dataset="CLASSES",
                                 image=work / "images" / f"{case_id}.nii.gz",
                                 label=work / "labels" / f"{case_id}.nii.gz")
        image, label, spacing = load_case(record, device)
        spacing = [float(s) for s in spacing[:3]]
        centre = locate_heart(image, spacing, crops, geometry["full_extent_mm"],
                              geometry["full_size"], 0.5, geometry["percentile"], "freq")
        truth = myo_centre(label)
        error = float(np.hypot((centre[0] - truth[0]) * spacing[0],
                               (centre[1] - truth[1]) * spacing[1]))
        oracle = predict_cascade(image, spacing, cascades, truth, geometry["roi_extent_mm"],
                                 geometry["roi_size"], geometry["percentile"])
        gt_myo, gt_scar = label.round() >= 1, label.round() == 2
        myo, scar = oracle.myocardium >= v1_t["myo"], oracle.scar >= v1_t["scar"]
        dice = lambda a, b: float(2 * (a & b).sum() / max(int(a.sum() + b.sum()), 1))  # noqa: E731
        diagnostics.append({"case_id": case_id, "centre_error_mm": round(error, 1),
                            "oracle_dice_myo": dice(myo, gt_myo),
                            "oracle_dice_scar": (dice(scar, gt_scar)
                                                 if manifest[case_id]["scar_labelled"] else None)})
    table = pd.concat(patients_all, ignore_index=True)
    table.to_csv(out / "patients.csv", index=False)
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(out / "diagnostics_v1.csv", index=False)

    summary = {"preregistration": "JOURNAL 2026-10-12 Karim", "n": len(manifest),
               "n_scar_labelled": int(sum(m["scar_labelled"] for m in manifest.values())),
               "models": {}, "deltas_dice_myo": {}, "deltas_hd95_myo": {},
               "detector_misses_gt20mm": int((diag.centre_error_mm > 20).sum()),
               "centre_error_mm_median": float(diag.centre_error_mm.median()),
               "oracle_roi_v1": {"dice_myo": round(diag.oracle_dice_myo.mean(), 4),
                                 "dice_scar_5": round(diag.oracle_dice_scar.dropna().mean(), 4)}}
    for model, block in table.groupby("model", sort=False):
        scar = block[block.scar_labelled]
        summary["models"][model] = {
            "dice_myo": cc.paired(block.dice_myo.to_numpy(), np.zeros(len(block)), (0.95,)),
            "hd95_myo_mm": round(block.hd95_myo.mean(), 3),
            "hd95_myo_median_mm": round(block.hd95_myo.median(), 3),
            "dice_scar_5_raw": round(scar.dice_scar_raw.mean(), 4),
            "dice_scar_5_l2": round(scar.dice_scar_l2.mean(), 4),
            "scar_found_5_l2": f"{int(scar.scar_pred_l2.sum())}/{len(scar)}",
            "per_case_scar_raw": scar.set_index("case_id").dice_scar_raw.round(3).to_dict()}
    v1 = table[table.model == "v1_ens"].set_index("case_id")
    for other in ("ctrl_attention2d", "nnunet_2d"):
        o = table[table.model == other].set_index("case_id").loc[v1.index]
        summary["deltas_dice_myo"][f"v1 - {other}"] = cc.paired(v1.dice_myo.to_numpy(),
                                                                 o.dice_myo.to_numpy(), (0.95,))
        summary["deltas_hd95_myo"][f"v1 - {other}"] = cc.paired(v1.hd95_myo.to_numpy(),
                                                                 o.hd95_myo.to_numpy(), (0.95,))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                 default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("convert", "nnunet", "evaluate"))
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--work", default=str(NNUNET_BASE / "external" / "karim"))
    parser.add_argument("--out", default="outputs/external/karim")
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--source", default="outputs/cv_freq")
    parser.add_argument("--controls", default="outputs/cv_controls")
    parser.add_argument("--nnunet-features", default="outputs/nnunet_2d/features/nnunet_2d")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    {"convert": command_convert, "nnunet": command_nnunet,
     "evaluate": command_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
