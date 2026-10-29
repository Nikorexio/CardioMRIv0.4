"""Inventory of every cardiac-MRI case available to v0.4 (PLAN.md, stage 0).

One row per case: dataset, source split, modality, geometry (shape, spacing, field of view),
intensity range, label values, myocardium / scar volume, QC flags, and for EMIDEC the clinical
fields of the accompanying ``Case *.txt``.  Nothing is trained or predicted here; the table is
the input of the manifest builder (``scripts/v4_manifest.py``) and of the data audit (stage 1).

    python -I scripts/v4_inventory.py [--out outputs/v4/inventory]

Label encodings (read from the datasets' documentation and checked here):
* EMIDEC: 1 LV cavity, 2 myocardium, 3 infarct, 4 no-reflow  -> myo {2,3,4}, scar {3,4}
* MyoPS: 200 myo, 500 LV, 600 RV, 1220 edema, 2221 scar       -> myo {200,1220,2221}, scar {2221}
* CMR-MULTI LGE: 1 LV cavity, 2 myo, 3 scar, 4 RV              -> myo {2,3}, scar {3}
* ACDC: 1 RV, 2 myo, 3 LV cavity                               -> myo {2}
* Karim: separate myocardium / infarct masks (NRRD)
* CMR-MULTI CINE: values recorded as found (checked in the audit)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardiomri_gpu import paths  # noqa: E402

from cardiomri_gpu.nifti import read_nifti  # noqa: E402

DATA = paths.get("data_root")
CMR_MULTI = paths.get("hf_cmr_multi") / "snapshots"

MYO = {"EMIDEC": (2, 3, 4), "MyoPS": (200, 1220, 2221), "CMR-MULTI-LGE": (2, 3), "ACDC": (2,)}
SCAR = {"EMIDEC": (3, 4), "MyoPS": (2221,), "CMR-MULTI-LGE": (3,), "ACDC": ()}


def cmr_multi_root() -> Path:
    snapshots = sorted(p for p in CMR_MULTI.iterdir() if p.is_dir())
    if len(snapshots) != 1:
        raise RuntimeError(f"expected one CMR-MULTI snapshot, found {snapshots}")
    return snapshots[0]


# --------------------------------------------------------------------------- #
# readers: all return (array (S, H, W) or (H, W, S) as on disk, spacing per axis, slice axis)
# --------------------------------------------------------------------------- #

def read_volume(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    if path.name.endswith((".nii", ".nii.gz")):
        array, spacing = read_nifti(path)
        return np.asarray(array), tuple(float(s) for s in spacing)
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)                 # (S, H, W) -> make it (W, H, S)-like
    return np.transpose(array, (2, 1, 0)), tuple(float(s) for s in image.GetSpacing())


def read_clinical(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = re.sub(r"[^A-Za-z0-9]+", "_", key).strip("_").lower()
        fields[f"clin_{key}"] = value.strip()
    return fields


def describe(image_path: Path, label_path: Path | None, key: str | None,
             scar_path: Path | None = None) -> dict:
    image, spacing = read_volume(image_path)
    row: dict = {"shape": "x".join(map(str, image.shape)),
                 "spacing": "x".join(f"{s:.4g}" for s in spacing[:image.ndim])}
    if image.ndim >= 3:
        row["n_slices"] = int(image.shape[2])
        row["fov_x_mm"] = round(image.shape[0] * spacing[0], 1)
        row["fov_y_mm"] = round(image.shape[1] * spacing[1], 1)
        row["slice_mm"] = round(spacing[2], 3)
        row["inplane_mm"] = round(min(spacing[0], spacing[1]), 4)
        row["anisotropic_px"] = bool(abs(spacing[0] - spacing[1]) > 1e-3)
    finite = image[np.isfinite(image)].astype(np.float64)
    row.update(int_min=float(finite.min()), int_max=float(finite.max()),
               int_p1=float(np.percentile(finite, 1)), int_p99=float(np.percentile(finite, 99)),
               signed=bool(finite.min() < 0))
    if label_path is None:
        row["labelled"] = False
        return row
    label, _ = read_volume(label_path)
    label = np.rint(label).astype(np.int64)
    row["labelled"] = True
    row["label_values"] = " ".join(map(str, np.unique(label).tolist()))
    row["label_shape_ok"] = label.shape == image.shape
    voxel_ml = float(np.prod(spacing[:3])) / 1000.0 if image.ndim >= 3 else float("nan")
    if key == "KARIM":
        myo = label > 0
        scar = None
        if scar_path is not None:
            scar_arr, _ = read_volume(scar_path)
            scar = scar_arr > 0
            myo = myo | scar
    elif key in MYO:
        myo = np.isin(label, MYO[key])
        scar = np.isin(label, SCAR[key]) if SCAR[key] else None
    else:
        return row
    myo_slices = myo.any(axis=(0, 1)) if myo.ndim == 3 else np.array([myo.any()])
    row["myo_ml"] = round(float(myo.sum()) * voxel_ml, 2)
    row["n_myo_slices"] = int(myo_slices.sum())
    if scar is not None:
        scar_slices = scar.any(axis=(0, 1)) if scar.ndim == 3 else np.array([scar.any()])
        healthy = myo & ~scar
        row["scar_ml"] = round(float(scar.sum()) * voxel_ml, 2)
        row["n_scar_slices"] = int(scar_slices.sum())
        row["has_scar"] = bool(scar.any())
        row["scar_fraction_of_myo"] = round(float(scar.sum()) / max(int(myo.sum()), 1), 4)
        # QC: scar labelled but no scar-free myocardium on any slice that has myocardium
        row["qc_no_healthy_myo"] = bool(scar.any() and not healthy.any())
        healthy_slices = healthy.any(axis=(0, 1)) if healthy.ndim == 3 else np.array([healthy.any()])
        row["qc_slices_all_scar"] = int((myo_slices & ~healthy_slices).sum())
    # QC: extent of the LV region across slices relative to the frame (pre-cropped sets)
    region = label > 0
    if region.ndim == 3 and region.any():
        xs = np.where(region.any(axis=(1, 2)))[0]
        ys = np.where(region.any(axis=(0, 2)))[0]
        row["label_bbox_x_mm"] = round((xs[-1] - xs[0] + 1) * spacing[0], 1)
        row["label_bbox_y_mm"] = round((ys[-1] - ys[0] + 1) * spacing[1], 1)
    return row


# --------------------------------------------------------------------------- #
# dataset walkers
# --------------------------------------------------------------------------- #

def emidec_rows() -> list[dict]:
    root = DATA / "emidec-dataset-1.0.1"
    splits = {r["case_id"]: r["split"] for r in csv.DictReader(
        open(ROOT / "data/emidec_manifest_seed2026.csv", encoding="utf-8"))}
    rows = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("Case_")):
        cid = case_dir.name
        row = {"dataset": "EMIDEC", "case_id": cid, "modality": "LGE",
               "source_split": splits.get(cid, "?"),
               "group": "pathological" if cid.startswith("Case_P") else "normal",
               "image": str(case_dir / "Images" / f"{cid}.nii.gz"),
               "label": str(case_dir / "Contours" / f"{cid}.nii.gz")}
        row.update(describe(Path(row["image"]), Path(row["label"]), "EMIDEC"))
        row.update(read_clinical(root / f"{cid.replace('_', ' ')}.txt"))
        rows.append(row)
    return rows


def emidec_unlabelled_rows() -> list[dict]:
    root = DATA / "emidec-segmentation-testset-1.0.0"
    rows = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("Case_")):
        cid = case_dir.name
        row = {"dataset": "EMIDEC-UNL", "case_id": f"EMIDECU_{cid[5:]}", "modality": "LGE",
               "source_split": "challenge_test", "group": "unknown",
               "image": str(case_dir / "Images" / f"{cid}.nii.gz"), "label": ""}
        row.update(describe(Path(row["image"]), None, None))
        row.update(read_clinical(root / f"{cid.replace('_', ' ')}.txt"))
        rows.append(row)
    return rows


def myops_rows() -> list[dict]:
    root = DATA / "MyoPS 2020 Dataset"
    rows = []
    for image in sorted((root / "train25").glob("myops_training_*_DE.nii.gz")):
        number = image.name.split("_")[2]
        label = root / "train25_myops_gd" / f"myops_training_{number}_gd.nii.gz"
        row = {"dataset": "MyoPS", "case_id": f"MyoPS_{number}", "modality": "LGE",
               "source_split": "train25", "group": "pathological",
               "image": str(image), "label": str(label)}
        row.update(describe(image, label, "MyoPS"))
        rows.append(row)
    return rows


def cmr_multi_rows(sequence: str) -> list[dict]:
    base = cmr_multi_root() / f"{sequence}_MULTI"
    key = "CMR-MULTI-LGE" if sequence == "LGE" else "CMR-MULTI-CINE"
    rows = []
    for split in ("TR", "VAL", "TST"):
        folder = base / f"SAX_{split}"
        for image in sorted((folder / "image").glob("*.nii.gz")):
            label = folder / "anno" / image.name
            stem = image.name.replace(".nii.gz", "")
            row = {"dataset": key, "case_id": f"CMRM_{stem}", "modality": sequence,
                   "source_split": split, "group": "unknown",
                   "image": str(image), "label": str(label) if label.exists() else ""}
            row.update(describe(image, label if label.exists() else None, key))
            rows.append(row)
    return rows


def karim_rows() -> list[dict]:
    root = DATA / "karim_lv_scar"
    rows = []
    for image in sorted(root.rglob("*_de.nrrd"), key=lambda p: int(p.name[1:].split("_")[0])):
        stem = image.name[:-len("_de.nrrd")]
        infarct = image.with_name(f"{stem}_de_infarct.nrrd")
        row = {"dataset": "Karim", "case_id": f"karim_{stem}", "modality": "LGE",
               "source_split": image.parent.name, "group": "pathological",
               "image": str(image), "label": str(image.with_name(f"{stem}_myo.nrrd")),
               "scar_label": str(infarct) if infarct.exists() else ""}
        row.update(describe(image, Path(row["label"]), "KARIM",
                            infarct if infarct.exists() else None))
        if not infarct.exists():
            row.pop("has_scar", None)
            row["scar_labelled"] = False
        else:
            row["scar_labelled"] = True
        rows.append(row)
    return rows


def acdc_rows() -> list[dict]:
    root = DATA / "ACDC"
    rows = []
    for split, folder in (("training", root), ("testing", root / "testing")):
        for case_dir in sorted(p for p in folder.iterdir() if p.is_dir() and p.name.startswith("patient")):
            info = dict(line.split(":", 1) for line in
                        (case_dir / "Info.cfg").read_text().splitlines() if ":" in line)
            info = {k.strip(): v.strip() for k, v in info.items()}
            ed = int(info["ED"])
            image = case_dir / f"{case_dir.name}_frame{ed:02d}.nii.gz"
            label = case_dir / f"{case_dir.name}_frame{ed:02d}_gt.nii.gz"
            row = {"dataset": "ACDC", "case_id": f"ACDC_{case_dir.name[7:]}", "modality": "CINE",
                   "source_split": split, "group": info.get("Group", "?"),
                   "image": str(image), "label": str(label) if label.exists() else "",
                   "frames": f"ED={info['ED']} ES={info['ES']}"}
            row.update(describe(image, label if label.exists() else None, "ACDC"))
            rows.append(row)
    return rows


def sunnybrook_rows() -> list[dict]:
    root = DATA / "Sunnybrook"
    table = list(csv.DictReader(open(root / "scd_patientdata.csv", encoding="utf-8-sig")))
    contours = root / "SCD_ManualContours"
    rows = []
    for entry in table:
        pid, original = entry["PatientID"].strip(), entry["OriginalID"].strip()
        patient_dir = root / pid
        if not patient_dir.is_dir():
            continue
        # contour folder names drop the leading zero of the number (SC-HF-I-1 -> SC-HF-I-01)
        prefix, number = original.rsplit("-", 1)
        cdir = contours / f"{prefix}-{int(number):02d}"
        icontours = sorted(cdir.rglob("*-icontour-manual.txt")) if cdir.is_dir() else []
        ocontours = sorted(cdir.rglob("*-ocontour-manual.txt")) if cdir.is_dir() else []
        series = {p.name: len(list(p.glob("*.dcm"))) for p in patient_dir.iterdir() if p.is_dir()}
        cine = sorted(name for name in series if name.upper().startswith("CINESAX"))
        row = {"dataset": "Sunnybrook", "case_id": f"SCD_{pid[3:]}", "modality": "CINE",
               "source_split": "all", "group": entry["Pathology"].strip(), "original_id": original,
               "image": str(patient_dir / cine[0]) if cine else "", "label": str(cdir),
               "labelled": bool(icontours), "n_icontours": len(icontours),
               "n_ocontours": len(ocontours), "cine_series": " ".join(f"{c}:{series[c]}" for c in cine),
               "n_series": len(series)}
        if cine:
            first = sorted((patient_dir / cine[0]).glob("*.dcm"))[0]
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(first))
            reader.ReadImageInformation()
            size, spacing = reader.GetSize(), reader.GetSpacing()
            row.update(shape=f"{size[0]}x{size[1]}", spacing=f"{spacing[0]:.4g}x{spacing[1]:.4g}",
                       fov_x_mm=round(size[0] * spacing[0], 1), fov_y_mm=round(size[1] * spacing[1], 1),
                       inplane_mm=round(min(spacing[0], spacing[1]), 4))
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "outputs/v4/inventory"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    walkers = [emidec_rows, emidec_unlabelled_rows, myops_rows, lambda: cmr_multi_rows("LGE"),
               karim_rows, acdc_rows, sunnybrook_rows, lambda: cmr_multi_rows("CINE")]
    rows: list[dict] = []
    for walker in walkers:
        part = walker()
        print(f"{part[0]['dataset'] if part else '?'}: {len(part)} cases", flush=True)
        rows.extend(part)
    columns: list[str] = []
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary: dict = {}
    for row in rows:
        s = summary.setdefault(row["dataset"], {"n": 0, "labelled": 0, "with_scar": 0,
                                                "qc_no_healthy_myo": [], "signed": 0})
        s["n"] += 1
        s["labelled"] += int(bool(row.get("labelled")))
        s["with_scar"] += int(bool(row.get("has_scar")))
        s["signed"] += int(bool(row.get("signed")))
        if row.get("qc_no_healthy_myo"):
            s["qc_no_healthy_myo"].append(row["case_id"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
