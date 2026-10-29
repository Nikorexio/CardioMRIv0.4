"""Export EMIDEC + MyoPS to nnU-Net v2 with OUR 5 folds (PLAN_NEXT.md, section A).

    python scripts/nnunet_export.py export      # writes nnUNet_raw/Dataset501_CardioLGE
    python scripts/nnunet_export.py splits      # writes splits_final.json into nnUNet_preprocessed
    python scripts/nnunet_export.py verify      # re-reads every exported case, checks labels/folds

Protocol (JOURNAL 2026-09-28 / PLAN_NEXT A):
* images: the same LGE volumes our pipeline reads (EMIDEC ``Images``, MyoPS ``*_DE``), original
  spacing, one channel ``LGE`` (z-score normalisation by nnU-Net);
* labels: our training target ``datasets.class_target`` -- 0 background, 1 myocardium without
  scar, 2 scar (EMIDEC no-reflow -> scar; MyoPS edema -> myocardium);
* region-based training: ``myocardium = {1, 2}``, ``scar = {2}`` -- exactly what we score;
* folds: nnU-Net fold k trains on our fold-k train + inner validation (84 patients) and
  validates on our held-out fold k (21 patients), so its validation predictions are
  out-of-fold exactly like ours (``outputs/cv_freq/fold_k/split.json``);
* EMIDEC test (20) -> ``imagesTs`` (no labels exported), predicted by the 5-fold ensemble.

Paths: ``--base`` (default: ``nnunet_work`` of ``cardiomri_gpu.paths``) holds nnUNet_raw / nnUNet_preprocessed /
nnUNet_results; set the three environment variables to these before calling nnU-Net.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardiomri_gpu.config import load_config  # noqa: E402
from cardiomri_gpu.datasets import class_target, emidec_records, myops_records  # noqa: E402
from cardiomri_gpu.nifti import read_nifti  # noqa: E402
from cardiomri_gpu.paths import get as local_path  # noqa: E402

EMIDEC_ROOT = r"${data_root}\emidec-dataset-1.0.1"     # cardiomri_gpu.paths
MYOPS_ROOT = r"${data_root}\MyoPS 2020 Dataset"
DATASET = "Dataset501_CardioLGE"


def paths(base: Path) -> dict[str, Path]:
    return {"raw": base / "nnUNet_raw" / DATASET,
            "preprocessed": base / "nnUNet_preprocessed" / DATASET,
            "results": base / "nnUNet_results"}


def nnunet_splits(source: Path) -> list[dict[str, list[str]]]:
    """Our folds as nnU-Net splits: train = our train + inner validation, val = held-out fold."""
    assignment = json.loads((source / "folds.json").read_text(encoding="utf-8"))
    splits = []
    for fold in range(assignment["n_folds"]):
        split = json.loads((source / f"fold_{fold}" / "split.json").read_text(encoding="utf-8"))
        train = sorted(split["train_emidec"] + split["train_myops"]
                       + split["val_emidec"] + split["val_myops"])
        val = sorted(split["heldout_emidec"] + split["heldout_myops"])
        splits.append({"train": train, "val": val})
    return splits


def to_sitk(array: np.ndarray, spacing, dtype) -> sitk.Image:
    """Our (X, Y, Z) array -> SimpleITK image (which indexes z, y, x) with the same spacing."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(np.asarray(array, dtype).transpose(2, 1, 0)))
    image.SetSpacing(tuple(float(s) for s in spacing[:3]))
    return image


def records(config):
    emidec = emidec_records(EMIDEC_ROOT, config.data.split_manifest)
    myops = myops_records(MYOPS_ROOT)
    return {r.case_id: r for r in emidec + myops}


def command_export(args) -> None:
    config = load_config(args.config)
    index = records(config)
    target = paths(Path(args.base))["raw"]
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    assignment = json.loads((Path(args.source) / "folds.json").read_text(encoding="utf-8"))
    training = sorted(c for f in assignment["folds"] for c in f["emidec"] + f["myops"])
    test = sorted(assignment["emidec_test"])
    manifest = {}
    for case_id in training + test:
        record = index[case_id]
        image, spacing = read_nifti(record.image)
        if image.ndim != 3:
            raise SystemExit(f"{case_id}: expected a 3-D volume, got {image.shape}")
        is_test = case_id in test
        folder = "imagesTs" if is_test else "imagesTr"
        sitk.WriteImage(to_sitk(image, spacing, np.float32),
                        str(target / folder / f"{case_id}_0000.nii.gz"), True)
        if not is_test:
            label, _ = read_nifti(record.label)
            classes = class_target(torch.from_numpy(np.asarray(label, np.float32)),
                                   record.dataset).numpy().astype(np.uint8)
            sitk.WriteImage(to_sitk(classes, spacing, np.uint8),
                            str(target / "labelsTr" / f"{case_id}.nii.gz"), True)
        manifest[case_id] = {"dataset": record.dataset, "split": "test" if is_test else "cv",
                             "image": str(record.image), "label": str(record.label),
                             "shape": list(image.shape), "spacing": [float(s) for s in spacing[:3]]}
        print(case_id, image.shape, flush=True)
    dataset_json = {
        "channel_names": {"0": "LGE"},
        "labels": {"background": 0, "myocardium": [1, 2], "scar": [2]},
        "regions_class_order": [1, 2],
        "numTraining": len(training),
        "file_ending": ".nii.gz",
        "name": DATASET,
        "description": "EMIDEC 80 (non-test) + MyoPS 25; labels = cardiomri_gpu.datasets."
                       "class_target (0 bg, 1 myocardium w/o scar, 2 scar incl. no-reflow); "
                       "folds = outputs/cv_freq. EMIDEC test 20 in imagesTs.",
    }
    (target / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")
    (target / "export_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (target / "splits_ours.json").write_text(json.dumps(nnunet_splits(Path(args.source)), indent=1),
                                             encoding="utf-8")
    print(f"exported {len(training)} training + {len(test)} test cases to {target}")


def command_splits(args) -> None:
    target = paths(Path(args.base))["preprocessed"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "splits_final.json").write_text(
        json.dumps(nnunet_splits(Path(args.source)), indent=1), encoding="utf-8")
    print("written", target / "splits_final.json")


def command_verify(args) -> None:
    """Every exported label equals class_target of the source; folds match ours."""
    config = load_config(args.config)
    index = records(config)
    base = paths(Path(args.base))
    raw = base["raw"]
    splits = nnunet_splits(Path(args.source))
    all_val = sorted(c for s in splits for c in s["val"])
    assert len(all_val) == len(set(all_val)) == 105, "held-out folds must partition 105 cases"
    for s in splits:
        assert not set(s["train"]) & set(s["val"]) and len(s["train"]) == 84 and len(s["val"]) == 21
    final = base["preprocessed"] / "splits_final.json"
    if final.exists():
        assert json.loads(final.read_text(encoding="utf-8")) == splits, "splits_final.json differs"
    exported = sorted(p.name[:-len(".nii.gz")] for p in (raw / "labelsTr").glob("*.nii.gz"))
    assert exported == all_val, "labelsTr must hold exactly the 105 CV cases"
    test = json.loads((Path(args.source) / "folds.json").read_text("utf-8"))["emidec_test"]
    assert not set(test) & set(exported), "EMIDEC test leaked into training"
    for case_id in exported:
        record = index[case_id]
        label, spacing = read_nifti(record.label)
        expected = class_target(torch.from_numpy(np.asarray(label, np.float32)),
                                record.dataset).numpy()
        written = sitk.ReadImage(str(raw / "labelsTr" / f"{case_id}.nii.gz"))
        array = sitk.GetArrayFromImage(written).transpose(2, 1, 0)
        assert np.array_equal(array, expected), case_id
        assert np.allclose(written.GetSpacing(), spacing[:3], atol=1e-5), case_id
        image = sitk.ReadImage(str(raw / "imagesTr" / f"{case_id}_0000.nii.gz"))
        assert image.GetSize() == written.GetSize(), case_id
    counts = {"EMIDEC": 0, "MyoPS": 0}
    for case_id in exported:
        counts[index[case_id].dataset] += 1
    print(f"verify OK: {len(exported)} labels ({counts}), 5 folds 84/21, test disjoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("export", "splits", "verify"))
    parser.add_argument("--config", default="configs/joint_physical.yaml")
    parser.add_argument("--source", default="outputs/cv_freq")
    parser.add_argument("--base", default=str(local_path("nnunet_work")))
    args = parser.parse_args()
    {"export": command_export, "splits": command_splits, "verify": command_verify}[args.command](args)


if __name__ == "__main__":
    main()
