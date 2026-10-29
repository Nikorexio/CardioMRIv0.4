"""Inference and evaluation.

The archived CPU pipeline walks a volume slice by slice, runs one forward pass
per slice, calls SciPy for the distance channel, and stitches the result back
with NumPy.  Here a whole volume -- all slices at once -- is a single batch, the
distance channel comes from the device EDT, and the restore step is one
``interpolate`` plus one scatter.

Threshold selection is also vectorised: the CPU code sweeps a grid of thresholds
inside a loop over patients; :func:`tune_thresholds` evaluates the whole grid for
all slices of a patient in one broadcast reduction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .aux_contrast import attach, load_aux
from .label_noise import shift_classes
from .datasets import (CaseRecord, window_scale, class_target, decode_label, fixed_box, heart_box,
                       load_case, percentile_scale, resize_image)
from .coupling import myo_channels
from .edt import normalized_distance_channel, seed_component
from .geometry import (centred_window, resample,
                       restore as restore_physical)
from .localize import locate
from .metrics import absolute_volume_difference, dice, hd95, uncertainty_error_auc


@dataclass
class VolumePrediction:
    myocardium: torch.Tensor           # (S, H, W) probability in original geometry
    scar: torch.Tensor                 # (S, H, W)
    uncertainty: torch.Tensor | None   # (S, H, W)


@dataclass
class Thresholds:
    myo: float
    scar: float


def restore(prob: torch.Tensor, box: Sequence[int], shape: Sequence[int]) -> torch.Tensor:
    """Resize ``(S, 1, r, r)`` ROI probabilities back into the full frame."""
    x0, y0, x1, y1 = (int(v) for v in box)
    resized = F.interpolate(prob.float(), size=(y1 - y0, x1 - x0),
                            mode="bilinear", align_corners=False)
    out = torch.zeros((prob.shape[0], int(shape[0]), int(shape[1])),
                      device=prob.device, dtype=torch.float32)
    out[:, y0:y1, x0:x1] = resized[:, 0]
    return out


@torch.no_grad()
def predicted_roi_box(scaled: torch.Tensor, crop_net: nn.Module, threshold: float = 0.5,
                      margin: int = 10, full_size: int = 256) -> tuple[int, int, int, int]:
    """ROI box predicted by CropNet for a whole volume.

    Two details decide whether this works at all:

    * the per-slice probabilities are aggregated with a maximum over the stack
      before thresholding, because apical and basal slices can legitimately
      contain no heart, and a per-slice box would fall back to the full frame
      there;
    * the box is taken from the **connected component holding the strongest
      response**, not from the union of the thresholded mask.  With the union,
      one stray false-positive voxel doubles the box -- measured on the EMIDEC
      test split, that pushed the mean box IoU against the ground-truth heart
      box far below usability and cost the cascade most of its Dice, because the
      network was trained at one ROI scale and applied at another.  With the
      component rule the same weights give a mean box IoU of 0.86.
    """
    slices, height, width = scaled.shape
    full = resize_image(scaled.unsqueeze(1), full_size)
    probability = torch.sigmoid(crop_net.eval()(full).float())[:, 0]
    probability = F.interpolate(probability.unsqueeze(1), size=(height, width),
                                mode="bilinear", align_corners=False)[:, 0].amax(dim=0)
    mask = probability >= float(threshold)
    if not bool(mask.any()):
        return 0, 0, width, height
    flat = int(torch.argmax(torch.where(mask, probability, torch.zeros_like(probability))))
    component = seed_component(mask, (flat // width, flat % width))
    return heart_box(component, margin, (height, width))


@torch.no_grad()
def predict_volume(image: torch.Tensor, models: dict[str, nn.Module], model_key: str,
                   roi_norm: Sequence[float] | None = None, roi_size: int = 64,
                   percentile: tuple[float, float] = (1.0, 99.0),
                   boxes: Sequence[Sequence[int]] | None = None,
                   crop_threshold: float = 0.5, crop_margin: int = 10,
                   full_size: int = 256, autocast=None) -> VolumePrediction:
    """Run one model over a whole volume in a single batch.

    ``boxes=None`` and ``roi_norm`` given -> the fixed-ROI protocol.
    ``boxes=None`` and ``roi_norm=None`` -> CropNet predicts the ROI.
    """
    scaled = percentile_scale(image, *percentile)
    slices, height, width = scaled.shape
    device = scaled.device

    if boxes is None:
        if roi_norm is not None:
            box = fixed_box((height, width), roi_norm)
        else:
            box = predicted_roi_box(scaled, models["crop"], crop_threshold, crop_margin,
                                    full_size)
        boxes = [box] * slices
    unique_boxes = {tuple(b) for b in boxes}
    if len(unique_boxes) != 1:
        raise ValueError("predict_volume expects one ROI box per volume")
    box = next(iter(unique_boxes))
    x0, y0, x1, y1 = box

    roi = resize_image(scaled[:, y0:y1, x0:x1].unsqueeze(1), roi_size)

    uncertainty = None
    if model_key == "fib":
        myo_net = models["myo"].eval()
        scar_net = models["scar"].eval()
        context = autocast() if autocast is not None else torch.autocast("cpu", enabled=False)
        with context:
            myo_prob = torch.softmax(myo_net(roi).float(), dim=1)[:, 1:2]
        myo_prob = myo_prob.float()
        distance = normalized_distance_channel(myo_prob, 0.5, (1.0, 1.0))
        with context:
            out = scar_net(torch.cat([roi, myo_prob, distance], dim=1))
        myo_map = myo_prob
        scar_map = out["probs"][:, 2:3].float()
        uncertainty = restore(out["uncertainty"].float(), box, (height, width))
    else:
        model = models[model_key].eval()
        if model_key == "b25":
            index = torch.arange(slices, device=device)
            neighbours = torch.stack([index.sub(1).clamp_min(0), index,
                                      index.add(1).clamp_max(slices - 1)], dim=1)
            stack = scaled[neighbours][:, :, y0:y1, x0:x1]
            inputs = resize_image(stack, roi_size)
        else:
            inputs = roi
        probs = torch.softmax(model(inputs).float(), dim=1)
        myo_map = (probs[:, 1:2] + probs[:, 2:3])
        scar_map = probs[:, 2:3]

    return VolumePrediction(restore(myo_map, box, (height, width)),
                            restore(scar_map, box, (height, width)),
                            uncertainty)


@torch.no_grad()
def tune_thresholds(probabilities: dict[str, tuple[torch.Tensor, torch.Tensor]],
                    target: torch.Tensor, case_index: torch.Tensor, case_ids: Sequence[str],
                    start: float = 0.05, stop: float = 0.95, step: float = 0.025
                    ) -> dict[str, dict[str, float]]:
    """Pathology-sensitive threshold selection on the validation split.

    Identical rule to ``run_cpu_reproduction.tune_thresholds``:

    * the myocardium threshold maximises the mean patient-level Dice over all
      validation patients;
    * the scar threshold maximises the mean patient-level Dice over the
      *pathological* patients, with the fraction of normal patients that receive
      a false-positive scar voxel as a secondary criterion, and closeness to 0.5
      as the tie-break.

    The difference is mechanical: all thresholds and all patients are evaluated
    as one broadcast reduction instead of two nested Python loops.
    """
    device = target.device
    grid = torch.arange(start, stop + 1e-9, step, device=device, dtype=torch.float32)
    gt_myo = target > 0
    gt_scar = target >= 2          # scar, and no-reflow when it is a separate class
    pathological = [i for i, c in enumerate(case_ids) if c.upper().startswith("CASE_P")]
    normal = [i for i, c in enumerate(case_ids) if c.upper().startswith("CASE_N")]

    def patient_dice(probability: torch.Tensor, truth: torch.Tensor,
                     patients: Sequence[int]) -> torch.Tensor:
        """Mean over patients of the per-patient Dice, for every threshold."""
        scores = []
        for patient in patients:
            selector = case_index == patient
            prob = probability[selector].reshape(1, -1)
            true = truth[selector].reshape(1, -1)
            predicted = prob >= grid.reshape(-1, 1)
            intersection = (predicted & true).sum(dim=1).double()
            total = predicted.sum(dim=1).double() + true.sum().double()
            value = (2 * intersection + 1e-8) / (total + 1e-8)
            scores.append(torch.where(total == 0, torch.ones_like(value), value))
        if not scores:
            return torch.zeros_like(grid, dtype=torch.float64)
        return torch.stack(scores, dim=0).mean(dim=0)

    def normal_false_positive(probability: torch.Tensor) -> torch.Tensor:
        if not normal:
            return torch.zeros_like(grid, dtype=torch.float64)
        flags = []
        for patient in normal:
            selector = case_index == patient
            prob = probability[selector].reshape(1, -1)
            flags.append((prob >= grid.reshape(-1, 1)).any(dim=1).double())
        return torch.stack(flags, dim=0).mean(dim=0)

    all_patients = list(range(len(case_ids)))
    distance_to_half = (grid - 0.5).abs().double()
    out: dict[str, dict[str, float]] = {}
    for name, (myo_prob, scar_prob) in probabilities.items():
        myo_scores = patient_dice(myo_prob, gt_myo, all_patients)
        best_myo = int(torch.argmax(myo_scores - 1e-9 * distance_to_half))

        scar_scores = patient_dice(scar_prob, gt_scar, pathological)
        false_positive = normal_false_positive(scar_prob)
        # lexicographic (dice, -fp, -|t-0.5|) with weights small enough to act as
        # tie-breaks only
        ranking = scar_scores - 1e-6 * false_positive - 1e-9 * distance_to_half
        best_scar = int(torch.argmax(ranking))

        out[name] = {
            "myo": float(grid[best_myo]),
            "val_patient_dice_myo_all": float(myo_scores[best_myo]),
            "scar": float(grid[best_scar]),
            "val_patient_dice_scar_pathological": float(scar_scores[best_scar]),
            "val_normal_scar_fp_case_fraction": float(false_positive[best_scar]),
            "n_val_all": len(all_patients),
            "n_val_pathological": len(pathological),
            "n_val_normal": len(normal),
        }
    return out


@torch.no_grad()
def validation_probabilities(models: dict[str, nn.Module], cache,
                             model_keys: dict[str, str], batch_size: int = 256,
                             autocast=None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Myocardium / scar probability per slice for every model, on the ROI grid."""
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, key in model_keys.items():
        myo_chunks: list[torch.Tensor] = []
        scar_chunks: list[torch.Tensor] = []
        for start in range(0, len(cache), batch_size):
            roi = cache.roi_image[start:start + batch_size]
            if key == "fib":
                probability = torch.softmax(models["myo"].eval()(roi).float(), dim=1)[:, 1:2]
                distance = normalized_distance_channel(probability, 0.5, (1.0, 1.0))
                result = models["scar"].eval()(torch.cat([roi, probability, distance], dim=1))
                myo_chunks.append(probability[:, 0])
                scar_chunks.append(result["probs"][:, 2].float())
            else:
                inputs = cache.context[start:start + batch_size] if key == "b25" else roi
                probs = torch.softmax(models[key].eval()(inputs).float(), dim=1)
                myo_chunks.append(probs[:, 1] + probs[:, 2])
                scar_chunks.append(probs[:, 2])
        out[name] = (torch.cat(myo_chunks, dim=0), torch.cat(scar_chunks, dim=0))
    return out


@torch.no_grad()
def validation_probabilities_volumes(records: Sequence[CaseRecord],
                                     models: dict[str, nn.Module],
                                     model_map: dict[str, str],
                                     roi_norm: Sequence[float] | None, roi_size: int,
                                     device: torch.device,
                                     percentile: tuple[float, float] = (1.0, 99.0),
                                     crop_margin: int = 10, full_size: int = 256):
    """Validation probabilities produced by the **test-time** inference path.

    Thresholds must be selected under the conditions they will be applied in.
    With a fixed ROI the cached validation slices already are those conditions,
    but as soon as CropNet decides the ROI, tuning on ground-truth-cropped slices
    would pick thresholds for a geometry the test set never sees.  This runs the
    full volume path on the validation patients and returns flat per-voxel
    tensors in the original image geometry.
    """
    per_model: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {n: [] for n in model_map}
    targets: list[torch.Tensor] = []
    indices: list[torch.Tensor] = []
    case_ids: list[str] = []
    for case_index, record in enumerate(records):
        image, label, _ = load_case(record, device)
        target = class_target(label, record.dataset).reshape(-1)
        targets.append(target)
        indices.append(torch.full_like(target, case_index))
        case_ids.append(record.case_id)
        for name, key in model_map.items():
            prediction = predict_volume(image, models, key, roi_norm, roi_size, percentile,
                                        crop_margin=crop_margin, full_size=full_size)
            per_model[name].append((prediction.myocardium.reshape(-1),
                                    prediction.scar.reshape(-1)))
    probabilities = {name: (torch.cat([p[0] for p in chunks]),
                            torch.cat([p[1] for p in chunks]))
                     for name, chunks in per_model.items()}
    return probabilities, torch.cat(targets), torch.cat(indices), case_ids


@torch.no_grad()
def evaluate_case(record: CaseRecord, models: dict[str, nn.Module], model_name: str,
                  model_key: str, thresholds: Thresholds, roi_norm: Sequence[float] | None,
                  roi_size: int, device: torch.device,
                  percentile: tuple[float, float] = (1.0, 99.0),
                  crop_margin: int = 10, full_size: int = 256) -> dict[str, object]:
    """Patient-level metrics for one case, computed entirely on ``device``."""
    image, label, spacing = load_case(record, device)
    prediction = predict_volume(image, models, model_key, roi_norm, roi_size, percentile,
                                crop_margin=crop_margin, full_size=full_size)
    myo_pred = prediction.myocardium >= thresholds.myo
    scar_pred = prediction.scar >= thresholds.scar
    gt_myo, gt_scar = decode_label(label, record.dataset)
    # metrics are computed on the volume with the slice axis last, as on CPU
    to_volume = lambda t: t.permute(1, 2, 0).contiguous()  # noqa: E731
    myo_pred_v, scar_pred_v = to_volume(myo_pred), to_volume(scar_pred)
    gt_myo_v, gt_scar_v = to_volume(gt_myo), to_volume(gt_scar)
    physical = tuple(float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3])

    row: dict[str, object] = {
        "dataset": record.dataset,
        "case_id": record.case_id,
        "case_group": "pathological" if record.is_pathological else "normal",
        "model": model_name,
        "dice_myo": dice(myo_pred_v, gt_myo_v),
        "dice_scar": dice(scar_pred_v, gt_scar_v),
        "hd95_myo": hd95(myo_pred_v, gt_myo_v, physical),
        "hd95_scar": hd95(scar_pred_v, gt_scar_v, physical),
        "avd_myo": absolute_volume_difference(myo_pred_v, gt_myo_v),
        "avd_scar": absolute_volume_difference(scar_pred_v, gt_scar_v),
        "scar_pred_nonempty": bool(scar_pred.any()),
    }
    if prediction.uncertainty is not None:
        try:
            row["uncertainty_error_auc"] = uncertainty_error_auc(
                to_volume(prediction.uncertainty), scar_pred_v, gt_scar_v)
        except Exception:
            row["uncertainty_error_auc"] = float("nan")
    return row


def evaluate_records(records: Iterable[CaseRecord], models: dict[str, nn.Module],
                     model_map: dict[str, str], thresholds: dict[str, Thresholds],
                     roi_norm: Sequence[float] | None, roi_size: int,
                     device: torch.device, percentile: tuple[float, float] = (1.0, 99.0),
                     crop_margin: int = 10, full_size: int = 256) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in records:
        for model_name, model_key in model_map.items():
            rows.append(evaluate_case(record, models, model_name, model_key,
                                      thresholds[model_name], roi_norm, roi_size, device,
                                      percentile, crop_margin, full_size))
    return rows

DEFAULT_ROI_RULE = "freq"


@torch.no_grad()
def locate_heart(image: torch.Tensor, spacing: Sequence[float],
                 crop_net: nn.Module | Sequence[nn.Module],
                 full_extent_mm: float = 360.0, full_size: int = 256,
                 threshold: float = 0.5,
                 percentile: tuple[float, float] = (1.0, 99.0),
                 rule: str = DEFAULT_ROI_RULE) -> tuple[float, float]:
    """Heart centre in source pixel coordinates, predicted by CropNet.

    Runs on the common physical frame grid and maps the centre of the chosen
    detector component back to the source image.  Only the *centre* is taken
    from the detector -- the ROI size is fixed in millimetres, so a slightly
    loose or tight detection cannot change the scale the segmenters see.

    ``rule`` selects the component (:mod:`cardiomri_gpu.localize`):

    * ``"freq"`` (default since 2026-09-23) -- the component of the map "fraction
      of slices on which the detector fires" >= 0.5.  A false-positive blob on
      one basal slice cannot merge with the heart there.  Chosen on the CV
      out-of-fold patients: 0 of 420 gross misses (> 20 mm) against 28 of 420;
      REPORT §10.7.
    * ``"peak"`` -- the connected component of the stack maximum holding the
      strongest response: the rule of every run before 2026-09-23, kept so those
      numbers stay reproducible.

    ``crop_net`` may be a list of detectors; their probabilities are averaged.
    """
    nets = [crop_net] if isinstance(crop_net, nn.Module) else list(crop_net)
    centre, _ = locate(image, spacing, nets, rule, threshold=threshold,
                       full_extent_mm=full_extent_mm, full_size=full_size,
                       percentile=percentile)
    return centre


TTA_FLIPS: tuple[tuple[int, ...], ...] = ((), (-1,), (-2,), (-2, -1))
MYO_MODES = ("myosegnet", "refine")


def scar_pass(scar_net: nn.Module, roi: torch.Tensor, myo_prob: torch.Tensor, pitch: float,
              myo_mode: str = "myosegnet") -> dict[str, torch.Tensor]:
    """ScarSegNet on ``[roi, myocardium, distance]``, once or twice (``refine``)."""
    if myo_mode not in MYO_MODES:
        raise ValueError(f"unknown myo_mode {myo_mode!r}; expected one of {MYO_MODES}")
    out = scar_net.eval()(torch.cat([roi, myo_channels(myo_prob, (pitch, pitch))], dim=1))
    if myo_mode == "refine":
        refined = (1.0 - out["probs"][:, :1]).float().clamp(0.0, 1.0)
        distance = normalized_distance_channel(refined, 0.5, (pitch, pitch))
        out = scar_net.eval()(torch.cat([roi, refined, distance], dim=1))
    return out


@torch.no_grad()
def predict_cascade(image: torch.Tensor, spacing: Sequence[float],
                    models_list: Sequence[dict[str, nn.Module]],
                    centre: tuple[float, float], roi_extent_mm: float = 140.0,
                    roi_size: int = 192, percentile: tuple[float, float] = (1.0, 99.0),
                    tta: bool = False, myocardium_override: torch.Tensor | None = None,
                    myo_mode: str = "myosegnet", aux: torch.Tensor | None = None) -> VolumePrediction:
    """FibroSegNet cascade averaged over models and/or flips, in image geometry.

    * ``models_list`` -- one or more ``{"myo", "scar"}`` cascades (a fold ensemble);
    * ``tta`` -- four flips (none, W, H, H+W) through the *whole* cascade: the
      myocardium probability, its distance map and ScarSegNet all see the flipped
      ROI, and the outputs are flipped back before averaging;
    * ``myocardium_override`` -- ``(S, H, W)`` mask in image geometry fed to
      ScarSegNet instead of MyoSegNet's probability (the oracle-myocardium
      diagnostic); the returned myocardium map is then that mask.

    With one model, no TTA and no override this is exactly the ``"fib"`` branch of
    :func:`predict_volume_physical`.
    """
    window = centred_window(centre[0], centre[1], spacing, roi_extent_mm, roi_size)
    roi = attach(window_scale(image, window, percentile).unsqueeze(1), aux, window, percentile)  # 11a
    pitch = window.pitch_mm
    shape = tuple(image.shape[-2:])
    override = (resample(myocardium_override.float(), window, nearest=True).unsqueeze(1)
                if myocardium_override is not None else None)
    flips = TTA_FLIPS if tta else ((),)
    myo_sum = scar_sum = unc_sum = None
    for models in models_list:
        for dims in flips:
            flip = (lambda t: t.flip(dims)) if dims else (lambda t: t)   # noqa: E731
            x = flip(roi)
            if override is None:
                myo = torch.softmax(models["myo"].eval()(x).float(), dim=1)[:, 1:2]
            else:
                myo = flip(override)
            out = scar_pass(models["scar"], x, myo, pitch, myo_mode)
            scar = out["probs"][:, 2:].sum(dim=1, keepdim=True).float()
            unc = out["uncertainty"].float()
            myo, scar, unc = flip(myo), flip(scar), flip(unc)
            myo_sum = myo if myo_sum is None else myo_sum + myo
            scar_sum = scar if scar_sum is None else scar_sum + scar
            unc_sum = unc if unc_sum is None else unc_sum + unc
    n = float(len(models_list) * len(flips))
    return VolumePrediction(restore_physical(myo_sum / n, window, shape)[:, 0],
                            restore_physical(scar_sum / n, window, shape)[:, 0],
                            restore_physical(unc_sum / n, window, shape)[:, 0])


@torch.no_grad()
def predict_controls(image: torch.Tensor, spacing: Sequence[float], nets: Sequence[nn.Module],
                     key: str, centre: tuple[float, float], roi_extent_mm: float = 140.0,
                     roi_size: int = 192, percentile: tuple[float, float] = (1.0, 99.0)
                     ) -> VolumePrediction:
    """A softmax control (``b2``/``ba``/``b25``), one network or a fold ensemble.

    Probabilities are averaged over ``nets``; myocardium = classes >= 1, scar =
    classes >= 2, as in :func:`predict_volume_physical`.  The controls have no
    Dirichlet uncertainty, so ``uncertainty`` is the softmax entropy normalised
    by ``ln K`` and averaged over the networks -- the stand-in pre-registered for
    the component classifier (JOURNAL 2026-10-11).  With one network this equals
    the control branch of :func:`predict_volume_physical` for ``myocardium`` and
    ``scar``.
    """
    window = centred_window(centre[0], centre[1], spacing, roi_extent_mm, roi_size)
    roi = window_scale(image, window, percentile).unsqueeze(1)
    if key == "b25":
        index = torch.arange(roi.shape[0], device=roi.device)
        neighbours = torch.stack([index.sub(1).clamp_min(0), index,
                                  index.add(1).clamp_max(roi.shape[0] - 1)], dim=1)
        inputs = roi[:, 0][neighbours]
    else:
        inputs = roi
    prob_sum = entropy_sum = None
    for net in nets:
        probs = torch.softmax(net.eval()(inputs).float(), dim=1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1, keepdim=True)
        entropy = entropy / math.log(probs.shape[1])
        prob_sum = probs if prob_sum is None else prob_sum + probs
        entropy_sum = entropy if entropy_sum is None else entropy_sum + entropy
    probs, entropy = prob_sum / len(nets), entropy_sum / len(nets)
    shape = tuple(image.shape[-2:])
    return VolumePrediction(
        restore_physical(probs[:, 1:].sum(dim=1, keepdim=True), window, shape)[:, 0],
        restore_physical(probs[:, 2:].sum(dim=1, keepdim=True), window, shape)[:, 0],
        restore_physical(entropy, window, shape)[:, 0])


@torch.no_grad()
def predict_volume_physical(image: torch.Tensor, spacing: Sequence[float],
                            models: dict[str, nn.Module], model_key: str = "fib",
                            roi_extent_mm: float = 140.0, roi_size: int = 192,
                            full_extent_mm: float = 360.0, full_size: int = 256,
                            percentile: tuple[float, float] = (1.0, 99.0),
                            centre: tuple[float, float] | None = None,
                            crop_threshold: float = 0.5,
                            roi_rule: str = DEFAULT_ROI_RULE,
                            myo_mode: str = "myosegnet",
                            aux: torch.Tensor | None = None) -> VolumePrediction:
    """Whole-volume inference on the common physical grid.

    ``myo_mode="refine"`` (FibroSegNet only) runs ScarSegNet twice: the second
    pass gets ScarSegNet's own myocardium (``1 - p_outside``, scar included)
    instead of MyoSegNet's, because MyoSegNet tends to cut bright scar out of the
    myocardium (REPORT §10.13).  Scar and uncertainty come from the second pass;
    the returned myocardium stays MyoSegNet's, so its threshold keeps its meaning.

    ``centre=None`` asks CropNet where the heart is; passing a centre explicitly
    is how the oracle variant is measured.  Predictions are mapped back to the
    original image geometry, because that is where the ground truth lives.
    """
    if centre is None:
        centre = locate_heart(image, spacing, models["crop"], full_extent_mm, full_size,
                              crop_threshold, percentile, roi_rule)
    window = centred_window(centre[0], centre[1], spacing, roi_extent_mm, roi_size)
    roi = window_scale(image, window, percentile).unsqueeze(1)
    shape = tuple(image.shape[-2:])
    pitch = window.pitch_mm

    uncertainty = None
    if model_key == "fib":
        roi = attach(roi, aux, window, percentile)        # stage 11a (no-op when the switch is off)
        myo_prob = torch.softmax(models["myo"].eval()(roi).float(), dim=1)[:, 1:2]
        out = scar_pass(models["scar"], roi, myo_prob, pitch, myo_mode)
        # classes >= 2 are scar (and no-reflow when it is split out)
        myo_map, scar_map = myo_prob, out["probs"][:, 2:].sum(dim=1, keepdim=True).float()
        uncertainty = restore_physical(out["uncertainty"].float(), window, shape)[:, 0]
    else:
        if model_key == "b25":
            index = torch.arange(roi.shape[0], device=roi.device)
            neighbours = torch.stack([index.sub(1).clamp_min(0), index,
                                      index.add(1).clamp_max(roi.shape[0] - 1)], dim=1)
            inputs = roi[:, 0][neighbours]
        else:
            inputs = roi
        probs = torch.softmax(models[model_key].eval()(inputs).float(), dim=1)
        myo_map = probs[:, 1:].sum(dim=1, keepdim=True)
        scar_map = probs[:, 2:].sum(dim=1, keepdim=True)

    return VolumePrediction(restore_physical(myo_map, window, shape)[:, 0],
                            restore_physical(scar_map, window, shape)[:, 0],
                            uncertainty)


@torch.no_grad()
def validation_probabilities_physical(records, models: dict[str, nn.Module],
                                      model_map: dict[str, str], device: torch.device,
                                      roi_extent_mm: float = 140.0, roi_size: int = 192,
                                      full_extent_mm: float = 360.0, full_size: int = 256,
                                      percentile: tuple[float, float] = (1.0, 99.0),
                                      roi_rule: str = DEFAULT_ROI_RULE,
                                      myo_mode: str = "myosegnet"):
    """Validation probabilities through the physical-grid inference path."""
    per_model: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {n: [] for n in model_map}
    targets, indices, case_ids = [], [], []
    for case_index, record in enumerate(records):
        image, label, spacing = load_case(record, device)
        target = shift_classes(class_target(label, record.dataset), spacing, record.case_id, image).reshape(-1)  # 11h
        targets.append(target)
        indices.append(torch.full_like(target, case_index))
        case_ids.append(record.case_id)
        centre = locate_heart(image, spacing, models["crop"], full_extent_mm, full_size,
                              0.5, percentile, roi_rule)
        for name, key in model_map.items():
            prediction = predict_volume_physical(image, spacing, models, key, roi_extent_mm,
                                                 roi_size, full_extent_mm, full_size,
                                                 percentile, centre, myo_mode=myo_mode,
                                                 aux=load_aux(record, device))
            per_model[name].append((prediction.myocardium.reshape(-1),
                                    prediction.scar.reshape(-1)))
    probabilities = {name: (torch.cat([p[0] for p in chunks]),
                            torch.cat([p[1] for p in chunks]))
                     for name, chunks in per_model.items()}
    return probabilities, torch.cat(targets), torch.cat(indices), case_ids
