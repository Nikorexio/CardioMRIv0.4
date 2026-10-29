"""Data handling: manifests, label conventions, GPU preprocessing, slice cache.

Design notes
------------
The CPU pipeline rebuilds every slice on the host with NumPy/SciPy and feeds the
network one sample at a time.  Here the *whole* preprocessing chain --
percentile scaling, cropping, resampling, context stacking -- runs as batched
tensor ops on the target device, and the result stays resident there: EMIDEC is
708 slices, i.e. ~12 MB at 64x64 and ~104 MB at 192x192 in fp32.  An epoch then
touches no host memory at all.

Label conventions are taken from ``INTERFACES.md`` of v0.3.1.post1:

* EMIDEC -- myocardium ``{2,3,4}``, scar ``{3,4}``, no-reflow ``4``, LV cavity ``1``;
* MyoPS  -- myocardium ``{200,1220,2221}``, scar ``2221`` (LGE-only convention of
  the archived A--D experiment).
"""
from __future__ import annotations

import csv
import hashlib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import PhysicalWindow, centred_window, frame_window, mask_centre, resample
from .aux_contrast import attach, load_aux
from . import paths
from .label_noise import shift_classes
from .nifti import read_nifti

EMIDEC_MYOCARDIUM = (2, 3, 4)
EMIDEC_SCAR = (3, 4)
MYOPS_MYOCARDIUM = (200, 1220, 2221)
MYOPS_SCAR = (2221,)
# v0.4 sets (scripts/v4_inventory.py documents the encodings)
CMR_MULTI_LGE_MYOCARDIUM = (2, 3)        # 1 LV cavity, 2 myocardium, 3 scar, 4 RV
CMR_MULTI_LGE_SCAR = (3,)
ACDC_MYOCARDIUM = (2,)                   # 1 RV, 2 myocardium, 3 LV cavity
# Sunnybrook and CMR-MULTI CINE are converted to the ACDC encoding (scripts/v4_convert_cine.py)
ACDC_ENCODED = ("ACDC", "SUNNYBROOK", "CMR-MULTI-CINE")
DERIVED_PATHS = Path(__file__).resolve().parents[1] / "data" / "v4_derived_paths.csv"


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    image: Path
    label: Path
    split: str
    dataset: str
    fold: int = -1
    has_scar: bool | None = None

    @property
    def is_pathological(self) -> bool:
        """Scar present.  Taken from the ground truth when the record carries it (v0.4 manifest);
        otherwise from the EMIDEC naming convention, as in v0.3.2."""
        if self.has_scar is not None:
            return bool(self.has_scar)
        return self.case_id.upper().startswith("CASE_P")


# --------------------------------------------------------------------------- #
# manifests
# --------------------------------------------------------------------------- #

def read_split_manifest(path: str | Path) -> dict[str, str]:
    """Read ``case_id,...,split,...`` and return ``{case_id: split}``.

    Only the split assignment is taken from the archived manifest; the file
    paths in it point at the machine where the CPU run happened, so they are
    re-derived from the local dataset root.  This keeps the patient-wise split
    bit-identical to the CPU experiment, which is what makes the comparison fair.
    """
    mapping: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            mapping[row["case_id"].strip()] = row["split"].strip()
    if not mapping:
        raise ValueError(f"empty split manifest: {path}")
    return mapping


def emidec_records(root: str | Path, split_manifest: str | Path | None = None
                   ) -> list[CaseRecord]:
    """Discover ``Case_*/Images|Contours`` folders under an EMIDEC root."""
    root = paths.expand(root)
    if not root.is_dir():
        raise FileNotFoundError(f"EMIDEC root not found: {root}")
    splits = read_split_manifest(split_manifest) if split_manifest else {}
    records: list[CaseRecord] = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("Case_")):
        case_id = case_dir.name
        image = case_dir / "Images" / f"{case_id}.nii.gz"
        label = case_dir / "Contours" / f"{case_id}.nii.gz"
        if not image.exists() or not label.exists():
            continue
        records.append(CaseRecord(case_id, image, label,
                                  splits.get(case_id, "train"), "EMIDEC"))
    if splits:
        missing = sorted(set(splits) - {r.case_id for r in records})
        if missing:
            raise FileNotFoundError(f"cases in the manifest are missing on disk: {missing}")
    return records


def myops_records(root: str | Path) -> list[CaseRecord]:
    """Discover the 25 labelled MyoPS training cases (LGE/DE series)."""
    root = paths.expand(root)
    images = root / "train25"
    labels = root / "train25_myops_gd"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"MyoPS root must contain train25/ and train25_myops_gd/: {root}")
    records: list[CaseRecord] = []
    for image in sorted(images.glob("myops_training_*_DE.nii.gz")):
        case_number = image.name.split("_")[2]
        label = labels / f"myops_training_{case_number}_gd.nii.gz"
        if not label.exists():
            continue
        records.append(CaseRecord(f"MyoPS_{case_number}", image, label, "external", "MyoPS"))
    return records


# --------------------------------------------------------------------------- #
# label decoding
# --------------------------------------------------------------------------- #

def _isin(tensor: torch.Tensor, values: Sequence[int]) -> torch.Tensor:
    out = torch.zeros_like(tensor, dtype=torch.bool)
    for value in values:
        out |= tensor == value
    return out


def decode_label(label: torch.Tensor, dataset: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(myocardium, scar)`` boolean masks.

    ``"CLASSES"`` is a label already in the training encoding (0 background,
    1 myocardium without scar, 2 scar) -- the form external sets are converted
    to (``scripts/external_karim.py``).
    """
    key = dataset.upper()
    rounded = label.round()
    if key == "EMIDEC":
        return _isin(rounded, EMIDEC_MYOCARDIUM), _isin(rounded, EMIDEC_SCAR)
    if key == "MYOPS":
        return _isin(rounded, MYOPS_MYOCARDIUM), _isin(rounded, MYOPS_SCAR)
    if key == "CLASSES":
        return _isin(rounded, (1, 2)), _isin(rounded, (2,))
    if key == "CMR-MULTI-LGE":
        return _isin(rounded, CMR_MULTI_LGE_MYOCARDIUM), _isin(rounded, CMR_MULTI_LGE_SCAR)
    if key in ACDC_ENCODED:
        return _isin(rounded, ACDC_MYOCARDIUM), torch.zeros_like(rounded, dtype=torch.bool)
    raise ValueError(f"unsupported dataset: {dataset}")


def heart_region(label: torch.Tensor, dataset: str) -> torch.Tensor:
    """Region a ROI detector should find: everything EMIDEC annotates, per dataset.

    EMIDEC contours cover the left ventricle only, so ``label > 0`` is LV cavity
    plus myocardium plus scar.  The geometric analogue in MyoPS is
    ``{200, 500, 1220, 2221}`` -- LV myocardium, LV blood pool, edema, scar --
    with the right ventricle (``600``) excluded, otherwise the MyoPS box would be
    systematically wider than the one the detector was trained to produce.
    """
    key = dataset.upper()
    rounded = label.round()
    if key == "EMIDEC":
        return rounded > 0
    if key == "MYOPS":
        return _isin(rounded, (200, 500, 1220, 2221))
    if key == "CMR-MULTI-LGE":
        return _isin(rounded, (1, 2, 3))          # LV cavity + myocardium + scar, RV (4) excluded
    if key in ACDC_ENCODED:
        return _isin(rounded, (2, 3))             # myocardium + LV cavity, RV (1) excluded
    if key == "CLASSES":
        return rounded > 0
    raise ValueError(f"unsupported dataset: {dataset}")


def blood_pool(label: torch.Tensor, dataset: str) -> torch.Tensor | None:
    """LV cavity mask, or ``None`` when the dataset does not label it."""
    key = dataset.upper()
    rounded = label.round()
    values = {"EMIDEC": (1,), "MYOPS": (500,), "CMR-MULTI-LGE": (1,)}.get(key)
    if key in ACDC_ENCODED:
        values = (3,)
    return None if values is None else _isin(rounded, values)


def manifest_records(manifest: str | Path, roles: Sequence[str] | None = None,
                     datasets: Sequence[str] | None = None) -> list[CaseRecord]:
    """Records of the v0.4 manifest (``data/v4_manifest.csv``) for NIfTI-backed sets.

    ``split`` carries the manifest role, ``fold`` the CV fold (-1 outside cv/aux) and
    ``has_scar`` the ground-truth scar presence (``None`` when unknown).

    Sunnybrook and CMR-MULTI CINE are read from their NIfTI conversions listed in
    ``data/v4_derived_paths.csv``; cases missing there (not convertible) are skipped with a warning.
    """
    derived: dict[str, tuple[str, str]] = {}
    if DERIVED_PATHS.exists():
        with open(DERIVED_PATHS, newline="", encoding="utf-8") as handle:
            derived = {r["case_id"]: (paths.resolve(r["image"]), paths.resolve(r["label"]))
                       for r in csv.DictReader(handle)}
    records: list[CaseRecord] = []
    with open(manifest, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if roles is not None and row["role"] not in roles:
                continue
            if datasets is not None and row["dataset"] not in datasets:
                continue
            fold = int(row["fold"]) if row["fold"] not in ("", None) else -1
            has_scar = {"True": True, "False": False}.get(row["has_scar"])
            image, label = paths.resolve(row["image"]), paths.resolve(row["label"])
            if row["dataset"].upper() in ("SUNNYBROOK", "CMR-MULTI-CINE") and row["label"]:
                if row["case_id"] not in derived:
                    warnings.warn(f"{row['case_id']}: no NIfTI conversion -- skipped")
                    continue
                image, label = derived[row["case_id"]]
            records.append(CaseRecord(row["case_id"], Path(image), Path(label),
                                      row["role"], row["dataset"], fold, has_scar))
    return records


def class_target(label: torch.Tensor, dataset: str,
                 split_no_reflow: bool = False) -> torch.Tensor:
    """Training target: 0 outside, 1 myocardium, 2 scar[, 3 no-reflow].

    With ``split_no_reflow=True`` EMIDEC label 4 becomes its own class 3.
    No-reflow is a *hypointense* core inside *hyperintense* enhancement; merged
    into one class, the network has to map two opposite intensity patterns to
    the same output.  Every consumer of the prediction sums classes ``>= 2``
    back into "scar", so evaluation is unchanged.  MyoPS has no no-reflow label,
    so its targets are identical under both settings.
    """
    myocardium, scar = decode_label(label, dataset)
    target = torch.zeros(label.shape, dtype=torch.long, device=label.device)
    target[myocardium] = 1
    target[scar] = 2
    if split_no_reflow and dataset.upper() == "EMIDEC":
        target[label.round() == 4] = 3
    return target


# --------------------------------------------------------------------------- #
# preprocessing primitives (batched, device-resident)
# --------------------------------------------------------------------------- #

def percentile_scale(volume: torch.Tensor, low: float = 1.0, high: float = 99.0
                     ) -> torch.Tensor:
    """Slice-wise robust 1--99 percentile scaling to ``[0, 1]``.

    Equivalent to ``cardiomri.data.robust_percentile_scale_slicewise`` but for the
    whole stack at once.  Slices with a degenerate range become all-zero, exactly
    as in the CPU implementation.
    """
    if volume.ndim != 3:
        raise ValueError("expected (S, H, W)")
    flat = volume.reshape(volume.shape[0], -1).float()
    quantiles = torch.tensor([low / 100.0, high / 100.0], device=volume.device,
                             dtype=torch.float32)
    bounds = torch.quantile(flat, quantiles, dim=1)           # (2, S)
    lo, hi = bounds[0].view(-1, 1, 1), bounds[1].view(-1, 1, 1)
    span = hi - lo
    scaled = ((volume.float() - lo) / span.clamp_min(1e-12)).clamp(0.0, 1.0)
    valid = (span > 0) & torch.isfinite(lo) & torch.isfinite(hi)
    return torch.where(valid, scaled, torch.zeros_like(scaled))


def percentile_scale_masked(volume: torch.Tensor, inside: torch.Tensor, low: float = 1.0,
                            high: float = 99.0) -> torch.Tensor:
    """As :func:`percentile_scale`, but the percentiles of each slice are taken over the
    ``inside`` pixels only and every pixel outside is set to 0 after scaling.

    Used for windows that extend past the image (pre-cropped CMR-MULTI): ``grid_sample`` pads
    with raw 0, which for signed PSIR-like images lies inside the intensity range and became a
    grey frame (0.156 after scaling; JOURNAL 2026-10-16, stage 1, P1).
    """
    if volume.ndim != 3 or inside.shape != volume.shape:
        raise ValueError("expected (S, H, W) volume and mask of the same shape")
    flat = volume.reshape(volume.shape[0], -1).float()
    flat = torch.where(inside.reshape(flat.shape), flat, torch.full_like(flat, float("nan")))
    quantiles = torch.tensor([low / 100.0, high / 100.0], device=volume.device,
                             dtype=torch.float32)
    bounds = torch.nanquantile(flat, quantiles, dim=1)        # (2, S); NaN for empty slices
    lo, hi = bounds[0].view(-1, 1, 1), bounds[1].view(-1, 1, 1)
    span = hi - lo
    scaled = ((volume.float() - lo) / span.clamp_min(1e-12)).clamp(0.0, 1.0)
    valid = (span > 0) & torch.isfinite(lo) & torch.isfinite(hi)
    scaled = torch.where(valid, scaled, torch.zeros_like(scaled))
    return torch.where(inside, scaled, torch.zeros_like(scaled))


PAD_MODES = ("zeros", "masked")
_PAD_MODE = "zeros"


def set_pad_mode(mode: str) -> None:
    """Global preprocessing switch for windows that extend past the image.

    ``"zeros"`` -- v0.3.2 behaviour (raw zero padding, percentiles over the whole window); the
    default, so every v0.3.2 version reproduces unchanged.  ``"masked"`` -- v0.4 (P1):
    percentiles over the image part, outside = 0 after scaling.  v0.4 scripts set it
    explicitly at start-up and record it with their outputs.
    """
    global _PAD_MODE
    if mode not in PAD_MODES:
        raise ValueError(f"pad mode must be one of {PAD_MODES}")
    _PAD_MODE = mode


def get_pad_mode() -> str:
    return _PAD_MODE


def window_scale(image: torch.Tensor, window: PhysicalWindow,
                 percentile: tuple[float, float] = (1.0, 99.0)) -> torch.Tensor:
    """Resample ``(S, H, W)`` onto ``window`` and scale intensities -- the one preprocessing
    path of every physical window (ROI and detector frame), honouring the pad mode."""
    raw = resample(image, window)
    if _PAD_MODE == "zeros":
        return percentile_scale(raw, *percentile)
    inside = resample(torch.ones_like(image, dtype=torch.float32), window) > 0.5
    return percentile_scale_masked(raw, inside, *percentile)


CENTRE_RULES = ("bbox", "component")


def heart_mask(label: torch.Tensor, dataset: str, rule: str = "bbox") -> torch.Tensor:
    """Heart region used for the training ROI centre and the detector target.

    ``"bbox"`` -- every labelled heart voxel (v0.3.2).  ``"component"`` -- only the largest
    3-D connected component (P2): a stray label far from the heart (CMR-MULTI 045: 6.9 ml of
    LV-cavity label in the chest wall) otherwise moves the ROI centre by up to 84 mm.  On
    EMIDEC, MyoPS and ACDC the two rules agree on every training case.
    """
    region = heart_region(label, dataset)
    if rule == "bbox" or not bool(region.any()):
        return region
    if rule != "component":
        raise ValueError(f"centre rule must be one of {CENTRE_RULES}")
    from scipy import ndimage                     # local: scipy only needed for this rule
    components, count = ndimage.label(region.cpu().numpy())
    if count <= 1:
        return region
    sizes = np.bincount(components.ravel())[1:]
    keep = components == (1 + int(np.argmax(sizes)))
    return torch.from_numpy(keep).to(region.device)


def resize_image(batch: torch.Tensor, size: int | tuple[int, int]) -> torch.Tensor:
    """Bilinear resize of ``(N, C, H, W)``, ``align_corners=False`` as on CPU."""
    target = (size, size) if isinstance(size, int) else tuple(size)
    return F.interpolate(batch, size=target, mode="bilinear", align_corners=False)


def resize_label(batch: torch.Tensor, size: int | tuple[int, int]) -> torch.Tensor:
    """Nearest-neighbour resize of an integer label map ``(N, 1, H, W)``."""
    target = (size, size) if isinstance(size, int) else tuple(size)
    return F.interpolate(batch.float(), size=target, mode="nearest").long()


def bounding_boxes(masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slice ``[x0, y0, x1, y1]`` boxes of ``(N, H, W)`` boolean masks.

    Returns ``(boxes, valid)``; entries of empty slices are meaningless and
    flagged by ``valid``.  Fully vectorised -- no host loop over slices.
    """
    if masks.ndim != 3:
        raise ValueError("expected (N, H, W)")
    height, width = masks.shape[-2:]
    columns = masks.any(dim=1)                     # (N, W)
    rows = masks.any(dim=2)                        # (N, H)
    valid = columns.any(dim=1)
    x0 = columns.float().argmax(dim=1)
    x1 = width - columns.flip(1).float().argmax(dim=1)
    y0 = rows.float().argmax(dim=1)
    y1 = height - rows.flip(1).float().argmax(dim=1)
    return torch.stack([x0, y0, x1, y1], dim=1).float(), valid


def derive_fixed_roi(records: Iterable[CaseRecord], grid: int = 64,
                     device: torch.device | str = "cpu") -> np.ndarray:
    """Median normalised heart bounding box over *training* slices only.

    Reproduces the rule of the archived CPU run (``fixed_roi_config.json``):
    resize ``label > 0`` to ``grid`` with nearest neighbours, take the bounding
    box, normalise by ``grid``, take the component-wise median.
    """
    device = torch.device(device)
    boxes: list[torch.Tensor] = []
    for record in records:
        label, _ = read_nifti(record.label)
        volume = torch.from_numpy(np.ascontiguousarray(
            np.moveaxis(np.asarray(label, dtype=np.float32), -1, 0))).to(device)
        heart = (volume > 0).float().unsqueeze(1)
        resized = F.interpolate(heart, size=(grid, grid), mode="nearest")[:, 0] > 0
        case_boxes, valid = bounding_boxes(resized)
        if valid.any():
            boxes.append(case_boxes[valid] / float(grid))
    if not boxes:
        raise ValueError("no non-empty training heart masks were found")
    stacked = torch.cat(boxes, dim=0)
    # numpy.median averages the two central values for an even count, while
    # torch.median returns the lower one.  quantile(0.5) reproduces numpy, which
    # is what the archived fixed ROI was derived with.
    roi = torch.quantile(stacked.double(), 0.5, dim=0).cpu().numpy().astype(float)
    if not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
        raise ValueError(f"invalid normalised ROI: {roi.tolist()}")
    return roi


def fixed_box(shape: Sequence[int], roi_norm: Sequence[float]) -> tuple[int, int, int, int]:
    """Integer crop box, with the clamping rules of ``cpu_fixedroi.fixed_box``."""
    height, width = int(shape[0]), int(shape[1])
    x0 = int(round(float(roi_norm[0]) * width))
    y0 = int(round(float(roi_norm[1]) * height))
    x1 = int(round(float(roi_norm[2]) * width))
    y1 = int(round(float(roi_norm[3]) * height))
    x0 = max(0, min(width - 2, x0))
    x1 = max(x0 + 2, min(width, x1))
    y0 = max(0, min(height - 2, y0))
    y1 = max(y0 + 2, min(height, y1))
    return x0, y0, x1, y1


def heart_box(mask: torch.Tensor, margin: int, shape: Sequence[int]) -> tuple[int, int, int, int]:
    """Bounding box of a single heart mask with a margin (``_bbox_from_mask``)."""
    boxes, valid = bounding_boxes(mask.unsqueeze(0))
    if not bool(valid[0]):
        return 0, 0, int(shape[1]), int(shape[0])
    x0, y0, x1, y1 = (int(v) for v in boxes[0].tolist())
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(int(shape[1]), x1 + margin)
    y1 = min(int(shape[0]), y1 + margin)
    return x0, y0, x1, y1


# --------------------------------------------------------------------------- #
# slice cache
# --------------------------------------------------------------------------- #

@dataclass
class SliceCache:
    """All slices of a split, resident on one device."""

    roi_image: torch.Tensor                     # (N, 1, S, S)
    context: torch.Tensor                       # (N, 3, S, S)
    target: torch.Tensor                        # (N, S, S) in {0, 1, 2}
    roi_spacing: torch.Tensor                   # (N, 2) mm per ROI pixel
    case_index: torch.Tensor                    # (N,)
    case_ids: list[str] = field(default_factory=list)
    full_image: torch.Tensor | None = None      # (N, 1, F, F)
    crop_target: torch.Tensor | None = None     # (N, 1, F, F)

    def __len__(self) -> int:
        return int(self.roi_image.shape[0])

    @property
    def device(self) -> torch.device:
        return self.roi_image.device

    def to(self, device: torch.device | str) -> "SliceCache":
        device = torch.device(device)
        moved = {name: (value.to(device) if isinstance(value, torch.Tensor) else value)
                 for name, value in self.__dict__.items()}
        return SliceCache(**moved)

    def binary_target(self) -> torch.Tensor:
        """Myocardium-vs-background target for MyoSegNet."""
        return (self.target > 0).long()

    def nbytes(self) -> int:
        total = 0
        for value in self.__dict__.values():
            if isinstance(value, torch.Tensor):
                total += value.element_size() * value.numel()
        return total

    def case_slice_indices(self, case_id: str) -> torch.Tensor:
        index = self.case_ids.index(case_id)
        return (self.case_index == index).nonzero(as_tuple=True)[0]


def load_case(record: CaseRecord, device: torch.device | str = "cpu"
              ) -> tuple[torch.Tensor, torch.Tensor, tuple[float, ...]]:
    """Read one case and return ``(image (S,H,W), label (S,H,W), spacing)`` on device."""
    image, spacing = read_nifti(record.image)
    label, _ = read_nifti(record.label)
    if image.ndim == 2:
        image = image[..., None]
        label = label[..., None]
    if image.ndim != 3 or label.ndim != 3:
        raise ValueError(f"{record.case_id}: expected a 3-D volume with the slice axis last")
    if image.shape != label.shape:
        raise ValueError(f"{record.case_id}: image {image.shape} and label {label.shape} differ")
    device = torch.device(device)
    to_stack = lambda a, dtype: torch.from_numpy(  # noqa: E731 - local shorthand
        np.ascontiguousarray(np.moveaxis(np.asarray(a, dtype=dtype), -1, 0))).to(device)
    return to_stack(image, np.float32), to_stack(label, np.float32), spacing


def build_slice_cache(records: Sequence[CaseRecord], roi_norm: Sequence[float] | None,
                      roi_size: int = 64, device: torch.device | str = "cpu",
                      percentile: tuple[float, float] = (1.0, 99.0),
                      roi_mode: str = "fixed", crop_margin: int = 10,
                      full_size: int | None = None) -> SliceCache:
    """Preprocess a list of cases into one device-resident batch.

    ``roi_mode='fixed'``  -- the archived CPU protocol: one train-derived box for
    every slice of every patient.
    ``roi_mode='heart'``  -- per-slice ground-truth heart box plus margin, which is
    what the full cascade uses for training (CropNet predicts the box at
    inference time).
    """
    device = torch.device(device)
    rois: list[torch.Tensor] = []
    contexts: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    spacings: list[torch.Tensor] = []
    indices: list[torch.Tensor] = []
    fulls: list[torch.Tensor] = []
    crop_targets: list[torch.Tensor] = []
    case_ids: list[str] = []

    for case_index, record in enumerate(records):
        image, label, spacing = load_case(record, device)
        scaled = percentile_scale(image, *percentile)
        target_volume = class_target(label, record.dataset)
        slices = scaled.shape[0]
        in_plane = (float(spacing[0]) if len(spacing) > 0 else 1.0,
                    float(spacing[1]) if len(spacing) > 1 else 1.0)

        if full_size is not None:
            fulls.append(resize_image(scaled.unsqueeze(1), full_size))
            crop_targets.append(resize_label((label > 0).unsqueeze(1), full_size).float())

        if roi_mode == "fixed":
            if roi_norm is None:
                raise ValueError("roi_mode='fixed' requires roi_norm")
            boxes = [fixed_box(scaled.shape[-2:], roi_norm)] * slices
        elif roi_mode == "heart":
            # One box per patient, from the union of the heart masks, not one box
            # per slice.  Inference has to derive the ROI from CropNet over the
            # whole stack (apical slices can be empty), so training must see the
            # same geometry -- otherwise the network is trained at one ROI scale
            # and applied at another.
            heart = (label > 0).any(dim=0)
            boxes = [heart_box(heart, crop_margin, scaled.shape[-2:])] * slices
        else:
            raise ValueError(f"unknown roi_mode: {roi_mode}")

        # Context stack: previous / current / next slice, clamped at the ends.
        neighbours = torch.stack([
            torch.arange(slices, device=device).sub(1).clamp_min(0),
            torch.arange(slices, device=device),
            torch.arange(slices, device=device).add(1).clamp_max(slices - 1),
        ], dim=1)                                                        # (S, 3)

        same_box = len({tuple(b) for b in boxes}) == 1
        if same_box:
            x0, y0, x1, y1 = boxes[0]
            crop = scaled[:, y0:y1, x0:x1]
            rois.append(resize_image(crop.unsqueeze(1), roi_size))
            contexts.append(resize_image(crop[neighbours], roi_size))
            targets.append(resize_label(target_volume[:, y0:y1, x0:x1].unsqueeze(1),
                                        roi_size)[:, 0])
            step = torch.tensor([[in_plane[0] * (y1 - y0) / roi_size,
                                  in_plane[1] * (x1 - x0) / roi_size]], device=device)
            spacings.append(step.expand(slices, 2).clone())
        else:
            for k, (x0, y0, x1, y1) in enumerate(boxes):
                crop = scaled[k:k + 1, y0:y1, x0:x1]
                rois.append(resize_image(crop.unsqueeze(1), roi_size))
                stack = scaled[neighbours[k], y0:y1, x0:x1].unsqueeze(0)
                contexts.append(resize_image(stack, roi_size))
                targets.append(resize_label(target_volume[k:k + 1, y0:y1, x0:x1].unsqueeze(1),
                                            roi_size)[:, 0])
                spacings.append(torch.tensor([[in_plane[0] * (y1 - y0) / roi_size,
                                               in_plane[1] * (x1 - x0) / roi_size]],
                                             device=device))
        indices.append(torch.full((slices,), case_index, device=device, dtype=torch.long))
        case_ids.append(record.case_id)

    cache = SliceCache(
        roi_image=torch.cat(rois, dim=0),
        context=torch.cat(contexts, dim=0),
        target=torch.cat(targets, dim=0),
        roi_spacing=torch.cat(spacings, dim=0),
        case_index=torch.cat(indices, dim=0),
        case_ids=case_ids,
        full_image=torch.cat(fulls, dim=0) if fulls else None,
        crop_target=torch.cat(crop_targets, dim=0) if crop_targets else None,
    )
    return cache


def class_weights_from(cache: SliceCache, num_classes: int = 3) -> torch.Tensor:
    """Inverse-frequency class weights normalised to mean 1 (CPU convention)."""
    counts = torch.bincount(cache.target.reshape(-1), minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp_min(1))
    return weights / weights.mean()


def cache_fingerprint(cache: SliceCache) -> str:
    """Short hash of the cache contents, for the run manifest."""
    digest = hashlib.sha256()
    for tensor in (cache.roi_image, cache.target, cache.roi_spacing):
        digest.update(tensor.detach().float().cpu().numpy().tobytes())
    digest.update(",".join(cache.case_ids).encode("utf-8"))
    return digest.hexdigest()[:16]

# --------------------------------------------------------------------------- #
# common physical grid (see cardiomri_gpu.geometry for why)
# --------------------------------------------------------------------------- #

@dataclass
class PhysicalCache(SliceCache):
    """Slice cache built on a common physical grid, plus the windows to invert it."""

    windows: list[PhysicalWindow] = field(default_factory=list)
    dataset_index: torch.Tensor | None = None
    shapes: list[tuple[int, int]] = field(default_factory=list)


def build_physical_cache(records: Sequence[CaseRecord], device: torch.device | str = "cpu",
                         roi_extent_mm: float = 140.0, roi_size: int = 192,
                         full_extent_mm: float = 360.0, full_size: int = 256,
                         percentile: tuple[float, float] = (1.0, 99.0),
                         with_full_frame: bool = True,
                         split_no_reflow: bool = False,
                         centre_rule: str = "bbox") -> PhysicalCache:
    """Preprocess a mixed cohort onto one physical grid.

    Three differences from :func:`build_slice_cache`, each fixing a measured
    cohort mismatch (numbers from ``outputs/domain_gap``):

    1. **Fixed physical window instead of a fitted pixel box.**  The heart is
       73.0 mm wide in EMIDEC and 72.9 mm in MyoPS but 49 px against 99 px, so a
       box-and-resize makes the same organ appear at two scales.  A fixed
       ``roi_extent_mm`` window sampled to ``roi_size`` gives one pitch
       (0.729 mm/px by default -- MyoPS native, EMIDEC upsampled, neither
       decimated).
    2. **Square physical windows preserve aspect.**  EMIDEC frame aspect ratios
       run from 0.46 to 2.19; squashing them onto a square grid distorted anatomy
       anisotropically, and by a different amount than for the near-square MyoPS
       frames.
    3. **Intensity scaled inside the window, not over the raw frame.**  Frame-wide
       1--99 percentiles put the median EMIDEC myocardium at 0.698 and the MyoPS
       one at 0.254, because the frames contain different amounts of non-cardiac
       tissue.  Scoped to the window the gap drops to 0.393 vs 0.363.

    Training uses the ground-truth heart centre; inference gets it from CropNet.
    """
    device = torch.device(device)
    rois, contexts, targets, spacings, indices = [], [], [], [], []
    fulls, crop_targets, dataset_ids = [], [], []
    windows: list[PhysicalWindow] = []
    shapes: list[tuple[int, int]] = []
    case_ids: list[str] = []
    dataset_names: list[str] = []

    for case_index, record in enumerate(records):
        image, label, spacing = load_case(record, device)
        slices, height, width = image.shape
        in_plane = (float(spacing[0]) if len(spacing) > 0 else 1.0,
                    float(spacing[1]) if len(spacing) > 1 else 1.0)
        heart_volume = heart_mask(label, record.dataset, centre_rule)
        heart = heart_volume.any(dim=0)
        centre_y, centre_x = mask_centre(heart)
        window = centred_window(centre_y, centre_x, in_plane, roi_extent_mm, roi_size)

        # resample raw intensities first, scale inside the window afterwards
        roi = window_scale(image, window, percentile)
        # stage 11a: [LGE, C0, T2, flag] when the aux-contrast switch is on (unchanged otherwise)
        rois.append(attach(roi.unsqueeze(1), load_aux(record, device, training=True), window, percentile))
        # stage 11h: controlled per-patient contour offset (no-op unless set_label_shift(sd > 0))
        targets.append(shift_classes(resample(class_target(label, record.dataset, split_no_reflow).float(),
                                              window, nearest=True).long(),
                                     (window.pitch_mm, window.pitch_mm), record.case_id, roi))

        index = torch.arange(slices, device=device)
        neighbours = torch.stack([index.sub(1).clamp_min(0), index,
                                  index.add(1).clamp_max(slices - 1)], dim=1)
        contexts.append(roi[neighbours])

        pitch = window.pitch_mm
        spacings.append(torch.tensor([[pitch, pitch]], device=device).expand(slices, 2).clone())
        indices.append(torch.full((slices,), case_index, device=device, dtype=torch.long))
        windows.append(window)
        shapes.append((height, width))
        case_ids.append(record.case_id)
        dataset_names.append(record.dataset)
        dataset_ids.append(torch.full((slices,), 0 if record.dataset.upper() == "EMIDEC" else 1,
                                      device=device, dtype=torch.long))

        if with_full_frame:
            frame = frame_window((height, width), in_plane, full_extent_mm, full_size)
            fulls.append(window_scale(image, frame, percentile).unsqueeze(1))
            crop_targets.append(resample(heart_volume.float(), frame,
                                         nearest=True).unsqueeze(1))

    cache = PhysicalCache(
        roi_image=torch.cat(rois, dim=0),
        context=torch.cat(contexts, dim=0),
        target=torch.cat(targets, dim=0),
        roi_spacing=torch.cat(spacings, dim=0),
        case_index=torch.cat(indices, dim=0),
        case_ids=case_ids,
        full_image=torch.cat(fulls, dim=0) if fulls else None,
        crop_target=torch.cat(crop_targets, dim=0) if crop_targets else None,
        windows=windows,
        dataset_index=torch.cat(dataset_ids, dim=0),
        shapes=shapes,
    )
    cache.dataset_names = dataset_names
    return cache
