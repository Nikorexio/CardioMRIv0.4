"""Component-level classifier of predicted scar: true scar or false positive.

Why components and not patients
-------------------------------
The patient-level margin rule of REPORT §10.4 is derived from the false scar the
model produces on its *own training* normals -- 0 to 10 components per fold,
smaller than on unseen normals -- and it flips with every small change of the
model (REPORT §10.7).  Here every connected 3-D component of the predicted scar
is one sample, taken from **out-of-fold** predictions, and labelled by the
ground truth:

* *true*  -- the component touches ground-truth scar (>= 1 voxel);
* *false* -- it does not.

Removing a false component can only raise the patient's scar Dice (it removes
false-positive voxels and nothing else), so the classifier is trained on the
decision it is used for.  A patient left with no component has "no scar".

Features (fixed before any fit, JOURNAL 2026-09-27): log10 volume, number of
slices, fraction of voxels within 3 mm of the endocardium, mean Dirichlet
uncertainty, and the intensity contrast to the remote myocardium in robust SD
units -- the image-level analogue of the clinical n-SD criterion for LGE.

Two estimators: L2-penalised logistic regression (scikit-learn) and Firth's
penalised-likelihood logistic regression, implemented here (Newton iterations
on the Jeffreys-penalised likelihood; finite estimates under separation).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from .datasets import decode_label, load_case
from .geometry import centred_window, restore as restore_physical
from .aux_contrast import load_aux
from .inference import (DEFAULT_ROI_RULE, locate_heart, predict_cascade,
                        predict_volume_physical)
from .metrics import dice as mask_dice, hd95 as mask_hd95
from .nifti import read_nifti

FEATURES = ("log_volume", "slices", "endo_fraction", "uncertainty", "contrast")
STRUCTURE = np.ones((3, 3, 3), dtype=bool)          # 26-connectivity in (H, W, S)
ENDO_MM = 3.0


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #

def endocardial_distance(myocardium: np.ndarray, spacing_yx) -> np.ndarray:
    """In-plane distance (mm) to the LV cavity, slice by slice; ``inf`` without one.

    The cavity is what filling the holes of the predicted myocardium adds; on a
    slice where the ring is not closed there is no cavity and no distance.
    """
    out = np.full(myocardium.shape, np.inf, dtype=np.float32)
    for s in range(myocardium.shape[2]):
        ring = myocardium[:, :, s]
        cavity = ndimage.binary_fill_holes(ring) & ~ring
        if cavity.any():
            out[:, :, s] = ndimage.distance_transform_edt(~cavity, sampling=spacing_yx)
    return out


def robust_contrast(image: np.ndarray, component: np.ndarray, remote: np.ndarray) -> float:
    """(mean(component) - median(remote)) / (1.4826 MAD(remote)); 0 without remote."""
    values = image[remote]
    if values.size < 10:
        return 0.0
    median = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - median)))
    if spread <= 0:
        spread = float(values.std()) or 1.0
    return (float(image[component].mean()) - median) / spread


NETWORK_LAYERS = {"dec": lambda net: net.net.dec[-1],     # (B, 32, 192, 192), head input
                  "bot": lambda net: net.net.attn}        # (B, 256, 24, 24), after CBAM


@torch.no_grad()
def describe_case(record, models, thresholds: dict, geometry: dict, device,
                  network: bool = False, cascades: list | None = None, tta: bool = False,
                  oracle_myocardium: bool = False, return_masks: bool = False,
                  predictor=None, centre: tuple[float, float] | None = None):
    """Patient summary and one row per predicted scar component.

    Rows carry the voxel counts that make patient Dice exact for any subset of
    kept components (components are disjoint): Dice = 2 sum(overlap) /
    (sum(size) + |GT|), and 1 when both are empty.

    ``network=True`` adds ScarSegNet activations (``NETWORK_LAYERS``) averaged over
    each component: the maps are captured by forward hooks during the same
    inference pass, carried from the ROI grid back to the image geometry exactly
    like the probabilities, and pooled per component.

    ``cascades`` (list of ``{"myo", "scar"}``), ``tta`` and ``oracle_myocardium``
    switch the prediction to :func:`inference.predict_cascade` (fold ensemble,
    flip averaging, ground-truth myocardium fed to ScarSegNet).  ``models["crop"]``
    still decides the ROI centre.

    ``predictor(image, spacing, centre) -> VolumePrediction`` replaces the
    FibroSegNet prediction altogether (the softmax controls,
    :func:`inference.predict_controls`); ``network`` is then not supported.

    ``centre`` (v0.4) fixes the ROI centre instead of taking it from ``models["crop"]``
    (a cascade evaluated with another system's detector).  A record without a label file
    (unlabelled external sets) is described against an empty ground truth: the component
    features are valid, the GT-derived columns are not.
    """
    captured: dict[str, torch.Tensor] = {}
    handles = []
    if network:
        for name, layer in NETWORK_LAYERS.items():
            handles.append(layer(models["scar"]).register_forward_hook(
                lambda module, inputs, output, name=name: captured.__setitem__(
                    name, output.detach().float())))
    if str(record.label) in ("", ".") or not Path(record.label).is_file():
        image, spacing = read_nifti(record.image)
        image = torch.from_numpy(np.ascontiguousarray(
            np.moveaxis(np.asarray(image, dtype=np.float32), -1, 0))).to(device)
        label = torch.zeros_like(image)
    else:
        image, label, spacing = load_case(record, device)
    spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
    if centre is None:
        centre = locate_heart(image, spacing, models["crop"], geometry["full_extent_mm"],
                              geometry["full_size"], 0.5, geometry["percentile"],
                              geometry.get("roi_rule", DEFAULT_ROI_RULE))
    try:
        if predictor is not None:
            prediction = predictor(image, spacing, centre)
        elif cascades is not None or tta or oracle_myocardium:
            gt_myo_mask = (decode_label(label, record.dataset)[0]
                           if oracle_myocardium else None)
            prediction = predict_cascade(image, spacing, cascades or [models], centre,
                                         geometry["roi_extent_mm"], geometry["roi_size"],
                                         geometry["percentile"], tta, gt_myo_mask,
                                         myo_mode=geometry.get("myo_mode", "myosegnet"),
                                         aux=load_aux(record, device))
        else:
            prediction = predict_volume_physical(image, spacing, models, "fib",
                                                 geometry["roi_extent_mm"], geometry["roi_size"],
                                                 geometry["full_extent_mm"],
                                                 geometry["full_size"],
                                                 geometry["percentile"], centre,
                                                 myo_mode=geometry.get("myo_mode", "myosegnet"),
                                                 aux=load_aux(record, device))
    finally:
        for handle in handles:
            handle.remove()
    volume = lambda t: t.permute(1, 2, 0).contiguous().cpu().numpy()  # noqa: E731
    myocardium = volume(prediction.myocardium >= thresholds["myo"])
    scar = volume(prediction.scar >= thresholds["scar"])
    uncertainty = volume(prediction.uncertainty)
    raw = volume(image)
    gt_myo_t, gt_scar = decode_label(label, record.dataset)
    gt_scar = volume(gt_scar).astype(bool)
    unit = spacing[0] * spacing[1] * spacing[2]
    myo_t = (prediction.myocardium >= thresholds["myo"]).permute(1, 2, 0)
    gt_myo_v = gt_myo_t.permute(1, 2, 0)

    patient = {"dataset": record.dataset, "case_id": record.case_id,
               "gt_voxels": int(gt_scar.sum()), "has_true_scar": bool(gt_scar.any()),
               "unit_mm3": unit,
               "dice_myo": mask_dice(myo_t, gt_myo_v),
               "hd95_myo": mask_hd95(myo_t, gt_myo_v, tuple(spacing)),
               "roi_centre_y": float(centre[0]), "roi_centre_x": float(centre[1])}
    labels, count = ndimage.label(scar, structure=STRUCTURE)
    masks = {"labels": labels, "myocardium": myocardium, "gt_scar": gt_scar,
             "gt_myocardium": volume(gt_myo_t).astype(bool), "spacing": spacing}
    if count == 0:
        return (patient, [], masks) if return_masks else (patient, [])
    distance = endocardial_distance(myocardium, spacing[:2])
    remote = myocardium & ~scar
    pooled: dict[str, np.ndarray] = {}
    if network:
        window = centred_window(centre[0], centre[1], spacing, geometry["roi_extent_mm"],
                                geometry["roi_size"])
        # (H, W, S) labels -> (S*H*W,) in the (S, C, H, W) order of the restored maps
        flat = torch.from_numpy(labels).to(device).permute(2, 0, 1).reshape(-1)
        counts = torch.bincount(flat, minlength=count + 1).clamp_min(1).float()
        for name, maps in captured.items():
            restored = restore_physical(maps, window, image.shape[-2:])     # (S, C, H, W)
            values = restored.permute(0, 2, 3, 1).reshape(-1, restored.shape[1])
            sums = torch.zeros(count + 1, values.shape[1], device=device)
            sums.index_add_(0, flat, values)
            pooled[name] = (sums / counts[:, None]).cpu().numpy()
    rows = []
    for index in range(1, count + 1):
        component = labels == index
        size = int(component.sum())
        rows.append({
            "dataset": record.dataset, "case_id": record.case_id, "component": index,
            "size_voxels": size, "overlap_voxels": int((component & gt_scar).sum()),
            "log_volume": float(np.log10(size * unit)),
            "slices": int(component.any(axis=(0, 1)).sum()),
            "endo_fraction": float((distance[component] <= ENDO_MM).mean()),
            "uncertainty": float(uncertainty[component].mean()),
            "contrast": robust_contrast(raw, component, remote),
        })
        rows[-1]["is_true"] = rows[-1]["overlap_voxels"] > 0
        for name, table in pooled.items():
            width = len(str(table.shape[1] - 1))
            rows[-1].update({f"{name}_{j:0{width}d}": float(v)
                             for j, v in enumerate(table[index])})
    return (patient, rows, masks) if return_masks else (patient, rows)


# --------------------------------------------------------------------------- #
# patient-level scoring from component decisions
# --------------------------------------------------------------------------- #

def patient_dice(components, patients, keep: np.ndarray) -> np.ndarray:
    """Scar Dice per patient when only components with ``keep`` survive.

    ``components`` is a DataFrame aligned with ``keep``; ``patients`` a DataFrame
    with ``case_id`` and ``gt_voxels``.  Identical to ``metrics.dice`` on masks.
    """
    kept = components.assign(size=components.size_voxels * keep,
                             overlap=components.overlap_voxels * keep)
    sums = kept.groupby("case_id")[["size", "overlap"]].sum()
    merged = patients.set_index("case_id").join(sums).fillna({"size": 0, "overlap": 0})
    size, overlap, truth = (merged["size"].to_numpy(float), merged["overlap"].to_numpy(float),
                            merged["gt_voxels"].to_numpy(float))
    total = size + truth
    return np.where(total == 0, 1.0, (2 * overlap + 1e-8) / (total + 1e-8))


# --------------------------------------------------------------------------- #
# Firth logistic regression
# --------------------------------------------------------------------------- #

@dataclass
class FirthLogistic:
    """Firth (1993) bias-reduced logistic regression, intercept included.

    Maximises ``l(b) + 0.5 log det I(b)`` (Jeffreys prior).  The modified score is
    ``X'(y - p + h (1/2 - p))`` with ``h`` the diagonal of the weighted hat
    matrix; Newton steps use the Fisher information and are halved until the
    penalised likelihood increases.  Estimates stay finite under complete
    separation, which is exactly the regime a small, well-separated sample is in.
    """

    max_iter: int = 100
    tol: float = 1e-8
    coef_: np.ndarray | None = None      # (1 + n_features,), intercept first
    n_iter_: int = 0

    @staticmethod
    def _design(X):
        X = np.asarray(X, float)
        return np.hstack([np.ones((X.shape[0], 1)), X])

    @staticmethod
    def _penalised(beta, Z, y):
        eta = Z @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        info = Z.T @ (Z * w[:, None])
        sign, logdet = np.linalg.slogdet(info)
        loglik = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        return loglik + 0.5 * logdet, p, w, info

    def fit(self, X, y) -> "FirthLogistic":
        Z = self._design(X)
        y = np.asarray(y, float)
        beta = np.zeros(Z.shape[1])
        value, p, w, info = self._penalised(beta, Z, y)
        for iteration in range(self.max_iter):
            inverse = np.linalg.pinv(info)
            root = np.sqrt(w)[:, None] * Z
            hat = np.einsum("ij,jk,ik->i", root, inverse, root)
            score = Z.T @ (y - p + hat * (0.5 - p))
            step = inverse @ score
            scale = 1.0
            while True:
                candidate = beta + scale * step
                new_value, new_p, new_w, new_info = self._penalised(candidate, Z, y)
                if new_value >= value - 1e-12 or scale < 1e-6:
                    break
                scale *= 0.5
            beta, value, p, w, info = candidate, new_value, new_p, new_w, new_info
            self.n_iter_ = iteration + 1
            if np.max(np.abs(scale * step)) < self.tol:
                break
        self.coef_ = beta
        return self

    def modified_score(self, X, y) -> np.ndarray:
        """Firth score at the fitted coefficients; ~0 at convergence (for tests)."""
        Z = self._design(X)
        _, p, w, info = self._penalised(self.coef_, Z, np.asarray(y, float))
        root = np.sqrt(w)[:, None] * Z
        hat = np.einsum("ij,jk,ik->i", root, np.linalg.pinv(info), root)
        return Z.T @ (np.asarray(y, float) - p + hat * (0.5 - p))

    def predict_proba(self, X) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(self._design(X) @ self.coef_)))
        return np.column_stack([1 - p, p])


# --------------------------------------------------------------------------- #
# conformal risk control
# --------------------------------------------------------------------------- #

def crc_threshold(comps, patients, scores, alpha: float) -> float:
    """Conformal risk control of the fraction of normals keeping any scar.

    Loss of a normal patient at threshold lam: 1 if any of its components scores
    >= lam (non-increasing in lam, bounded by 1).  Returns the smallest lam with
    n/(n+1) * mean loss + 1/(n+1) <= alpha (Angelopoulos et al., 2022).
    """
    normals = patients.loc[~patients.has_true_scar, "case_id"]
    top = (pd.Series(scores, index=comps.index).groupby(comps.case_id).max()
           .reindex(normals).fillna(-np.inf).to_numpy())
    n = len(top)
    has_component = np.isfinite(top)
    # -inf first: when no calibration normal has a component, nothing needs removing
    for lam in np.concatenate([[-np.inf], np.sort(np.unique(top[has_component])), [np.inf]]):
        risk = float(np.mean(has_component & (top >= lam)))
        if n / (n + 1) * risk + 1 / (n + 1) <= alpha:
            return float(lam)
    return float("inf")
