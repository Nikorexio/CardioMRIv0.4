"""Convert the auxiliary cine sets without a plain NIfTI layout to NIfTI (PLAN.md, stage 1).

Both outputs use the **ACDC label encoding** (1 RV cavity, 2 LV myocardium, 3 LV cavity) at end-diastole,
so the rest of the code treats them like ACDC (``datasets.decode_label`` / ``heart_region``):

* **Sunnybrook** (DICOM + expert contour text files).  Contour file ``IM-0001-NNNN`` refers to
  InstanceNumber NNNN of the patient's ``CINESAX`` series (20 phases per slice location).  The epicardium
  (``ocontour``) is drawn only at end-diastole, so ED images = the images that have both an ``icontour`` and
  an ``ocontour``.  Slices are ordered by SliceLocation.  Only contoured slices are kept (Sunnybrook labels
  ~6-11 of the slices); RV is not labelled.
* **CMR-MULTI CINE SAX** (one NIfTI per case; the third axis is slice-major ``slice * n_frames + frame``,
  ``n_frames`` from ``sax_slice_info.json``; labels 1 LV myocardium, 2 LV cavity, 3 RV).  ED frame = the frame
  with the largest labelled LV cavity.  The third-axis spacing in the file is not a slice thickness; the
  converted volume gets the nominal 10 mm (stated, not measured -- only HD95 on these aux sets would use it).

Output: ``${data_root}/v4_derived/<set>/<case_id>_{image,label}.nii.gz`` and
``data/v4_derived_paths.csv`` (case_id -> converted image/label), read by ``datasets.manifest_records``.
An overlay PNG per set (first cases) is written for a visual check.

    python -I scripts/v4_convert_cine.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from skimage.draw import polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cardiomri_gpu import paths  # noqa: E402

from cardiomri_gpu.nifti import read_nifti  # noqa: E402

OUT = paths.get("data_root") / "v4_derived"
NOMINAL_SLICE_MM = 10.0


def write(array_xyz: np.ndarray, spacing: tuple[float, float, float], path: Path, label: bool) -> None:
    """Write an (X, Y, S) array so that ``read_nifti`` returns it unchanged."""
    image = sitk.GetImageFromArray(np.transpose(array_xyz, (2, 1, 0)).astype(np.int16 if label else np.float32))
    image.SetSpacing(tuple(float(s) for s in spacing))
    sitk.WriteImage(image, str(path), True)


def read_contour(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64).reshape(-1, 2)          # columns: x, y (pixels)


def dicom_info(path: Path) -> dict:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    get = lambda tag: reader.GetMetaData(tag).strip() if reader.HasMetaDataKey(tag) else None  # noqa: E731
    return {"instance": int(get("0020|0013")), "location": float(get("0020|1041") or 0.0),
            "thickness": float(get("0018|0050") or NOMINAL_SLICE_MM), "spacing": reader.GetSpacing()}


def convert_sunnybrook(rows: list[dict]) -> list[dict]:
    root = paths.get("data_root") / "Sunnybrook"
    table = list(csv.DictReader(open(root / "scd_patientdata.csv", encoding="utf-8-sig")))
    out_dir = OUT / "Sunnybrook"
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = []
    for entry in table:
        pid, original = entry["PatientID"].strip(), entry["OriginalID"].strip()
        prefix, number = original.rsplit("-", 1)
        cdir = root / "SCD_ManualContours" / f"{prefix}-{int(number):02d}"
        series = [p for p in (root / pid).iterdir() if p.is_dir() and p.name.upper().startswith("CINESAX")]
        if len(series) != 1:
            print(f"{pid}: {len(series)} CINESAX series -- skipped")
            continue
        files = {dicom_info(f)["instance"]: f for f in series[0].glob("*.dcm")}
        inner = {int(p.name.split("-")[2]): p for p in cdir.rglob("*-icontour-manual.txt")}
        outer = {int(p.name.split("-")[2]): p for p in cdir.rglob("*-ocontour-manual.txt")}
        ed = sorted(set(inner) & set(outer) & set(files))
        slices = []
        for instance in ed:
            info = dicom_info(files[instance])
            pixels = sitk.GetArrayFromImage(sitk.ReadImage(str(files[instance])))[0].astype(np.float32)  # (y, x)
            label = np.zeros(pixels.shape, dtype=np.int16)
            for path, value in ((outer[instance], 2), (inner[instance], 3)):
                xy = read_contour(path)
                rr, cc = polygon(xy[:, 1], xy[:, 0], pixels.shape)
                label[rr, cc] = value                                    # cavity overwrites myocardium
            slices.append((info["location"], pixels, label, info))
        if not slices:
            print(f"{pid}: no ED contours -- skipped")
            continue
        slices.sort(key=lambda s: s[0])
        image = np.stack([s[1].T for s in slices], axis=-1)              # (x, y, S)
        label = np.stack([s[2].T for s in slices], axis=-1)
        sp = slices[0][3]["spacing"]
        locations = np.array([s[0] for s in slices])
        gaps = np.diff(locations)
        step = float(np.median(np.abs(gaps))) if gaps.size else slices[0][3]["thickness"]
        case_id = f"SCD_{pid[3:]}"
        write(image, (sp[0], sp[1], step), out_dir / f"{case_id}_image.nii.gz", False)
        write(label, (sp[0], sp[1], step), out_dir / f"{case_id}_label.nii.gz", True)
        converted.append({"case_id": case_id, "image": str(out_dir / f"{case_id}_image.nii.gz"),
                          "label": str(out_dir / f"{case_id}_label.nii.gz"), "n_slices": len(slices),
                          "slice_step_mm": round(step, 2), "note": "ED, contoured slices only"})
    rows.extend(converted)
    return converted


def block_offset(image: np.ndarray, n_frames: int) -> int:
    """Offset of the first complete slice block when the depth is not a multiple of ``n_frames``.

    Consecutive phases of one slice are nearly identical (correlation ~0.999); the step to the next
    slice location drops it.  Seven volumes have a truncated first or last block (e.g. depth 330 =
    13 x 25 + 5).  The offset is the one whose block boundaries have the lowest mean correlation;
    incomplete blocks are dropped.  (A first version inferred the period instead and was wrong for 6 of 7
    -- the period from the json is right, the blocks are truncated.)"""
    depth = image.shape[2]
    flat = image.reshape(-1, depth).astype(np.float64)
    flat = (flat - flat.mean(0)) / (flat.std(0) + 1e-9)
    corr = (flat[:, :-1] * flat[:, 1:]).mean(0)                     # corr[z] between z and z+1
    scores = []
    for offset in range(n_frames):
        boundaries = np.arange(offset + n_frames - 1, depth - 1, n_frames)
        if offset > 0:
            boundaries = np.r_[offset - 1, boundaries]
        scores.append(corr[boundaries].mean())
    return int(np.argmin(scores))


def convert_cmr_cine(rows: list[dict]) -> list[dict]:
    snapshots = paths.get("hf_cmr_multi") / "snapshots"
    base = next(p for p in snapshots.iterdir() if p.is_dir()) / "CINE_MULTI"
    frames = {**json.load(open(base / "sax_slice_info.json"))}
    for extra in ("id_slice_info_valid.json", "sax_slice_info_test.json"):
        if (base / extra).exists():
            info = json.load(open(base / extra))
            if isinstance(info, dict):
                frames.update({k: v for k, v in info.items() if isinstance(v, int)})
    out_dir = OUT / "CMR-MULTI-CINE"
    out_dir.mkdir(parents=True, exist_ok=True)
    remap = np.array([0, 2, 3, 1], dtype=np.int16)                       # 1 myo->2, 2 LV->3, 3 RV->1
    converted = []
    for split in ("TR", "VAL"):
        for image_path in sorted((base / f"SAX_{split}" / "image").glob("*.nii.gz")):
            label_path = base / f"SAX_{split}" / "anno" / image_path.name
            if not label_path.exists():
                continue
            number = image_path.name.replace(".nii.gz", "").split("_")[-1]
            image, spacing = read_nifti(image_path)
            label, _ = read_nifti(label_path)
            n_frames = frames.get(number)
            if n_frames is None:
                print(f"CINE {split} {number}: no phase count -- skipped")
                continue
            image, label = np.asarray(image), np.asarray(label)
            trimmed = None
            if image.shape[2] % n_frames:
                offset = block_offset(image, n_frames)
                keep = (image.shape[2] - offset) // n_frames * n_frames
                trimmed = f"blocks from z={offset}, dropped {image.shape[2] - keep} incomplete phases"
                print(f"CINE {split} {number}: depth {image.shape[2]} with {n_frames} phases -> {trimmed}")
                image, label = image[..., offset:offset + keep], label[..., offset:offset + keep]
            n_slices = image.shape[2] // n_frames
            img4 = np.asarray(image).reshape(image.shape[0], image.shape[1], n_slices, n_frames)
            lab4 = np.rint(np.asarray(label)).astype(np.int16).reshape(img4.shape)
            cavity = (lab4 == 2).sum(axis=(0, 1, 2))
            ed = int(np.argmax(cavity))
            case_id = f"CMRM_CINE_SAX_{number}"
            write(img4[..., ed].astype(np.float32), (spacing[0], spacing[1], NOMINAL_SLICE_MM),
                  out_dir / f"{case_id}_image.nii.gz", False)
            write(remap[np.clip(lab4[..., ed], 0, 3)], (spacing[0], spacing[1], NOMINAL_SLICE_MM),
                  out_dir / f"{case_id}_label.nii.gz", True)
            converted.append({"case_id": case_id, "image": str(out_dir / f"{case_id}_image.nii.gz"),
                              "label": str(out_dir / f"{case_id}_label.nii.gz"), "n_slices": n_slices,
                              "slice_step_mm": NOMINAL_SLICE_MM,
                              "note": f"ED frame {ed} of {n_frames} (max LV cavity); slice step nominal"
                                      + (f"; {trimmed}" if trimmed else "")})
    rows.extend(converted)
    return converted


def overlay(converted: list[dict], title: str, path: Path, n: int = 6) -> None:
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.8), squeeze=False)
    for ax, item in zip(axes[0], converted[:n]):
        image, _ = read_nifti(item["image"])
        label, _ = read_nifti(item["label"])
        k = int(np.argmax((np.rint(label) == 2).sum(axis=(0, 1))))
        ax.imshow(image[..., k].T, cmap="gray")
        for value, colour in ((1, "orange"), (2, "lime"), (3, "deepskyblue")):
            if (np.rint(label[..., k]) == value).any():
                ax.contour((np.rint(label[..., k]) == value).T, levels=[0.5], colors=colour, linewidths=0.6)
        ax.set_title(f"{item['case_id']} z{k}", fontsize=7)
        ax.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    rows: list[dict] = []
    sunny = convert_sunnybrook(rows)
    cine = convert_cmr_cine(rows)
    with open(ROOT / "data/v4_derived_paths.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["case_id", "image", "label", "n_slices",
                                                    "slice_step_mm", "note"])
        writer.writeheader()
        writer.writerows(rows)
    audit = ROOT / "outputs/v4/audit"
    audit.mkdir(parents=True, exist_ok=True)
    overlay(sunny, "Sunnybrook -> ACDC-кодировка (зелёный миокард, голубой полость ЛЖ)",
            audit / "convert_Sunnybrook.png")
    overlay(cine, "CMR-MULTI CINE -> ACDC-кодировка, ED (оранжевый ПЖ)", audit / "convert_CMR-MULTI-CINE.png")
    print(f"Sunnybrook {len(sunny)}, CMR-MULTI CINE {len(cine)}")
    for name, items in (("Sunnybrook", sunny), ("CINE", cine)):
        s = np.array([i["n_slices"] for i in items])
        print(name, "slices min/median/max", s.min(), np.median(s), s.max())


if __name__ == "__main__":
    main()
