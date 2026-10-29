"""Беглый просмотр CMR-MULTI (LGE, короткая ось): что показывает v1_ens на чужом наборе.

Запуск из корня проекта v0.3.2:

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -I scripts/external_peek_cmr_multi.py --root <LGE_MULTI>

Это НЕ формальная внешняя проверка, а беглый просмотр по просьбе пользователя (JOURNAL 2026-10-11).
Ничего не обучается и не настраивается: v1_ens как есть — ансамбль пяти фолдовых CropNet + freq,
среднее пяти фолдовых каскадов, пороги — среднее фолдовых, классификатор компонент L2 (как
scripts/article_fig4_segmentation.py). Отдельной строкой — диагностика с оракульным центром ROI
(центр GT-контура ЛЖ): она использует разметку и качеством метода не является.

Метки CMR-MULTI SAX (карточка набора): 0 фон, 1 полость ЛЖ, 2 миокард ЛЖ, 3 рубец, 4 полость ПЖ.
Соответствие: миокард = {2, 3}, рубец = {3}; область сердца для оракульного ROI = {1, 2, 3}
(как у EMIDEC: только ЛЖ).

Результат: outputs/external_peek/cmr_multi/{cases.csv, summary.json, peek.png}.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cardiomri_gpu.scar_classifier as scmod                       # noqa: E402
from cardiomri_gpu.config import load_config                       # noqa: E402
from cardiomri_gpu.datasets import load_case                       # noqa: E402
from cardiomri_gpu.determinism import RunContext                   # noqa: E402
from cardiomri_gpu.inference import locate_heart, predict_cascade  # noqa: E402
from cardiomri_gpu.models import build_models                      # noqa: E402
from cardiomri_gpu.scar_classifier import FEATURES, describe_case  # noqa: E402

MYOCARDIUM, SCAR, HEART = (2, 3), (3,), (1, 2, 3)

_original_decode = scmod.decode_label


def decode_cmr_multi(label: torch.Tensor, dataset: str):
    """decode_label с поддержкой CMR-MULTI (только для этого просмотра)."""
    if dataset.upper() != "CMRMULTI":
        return _original_decode(label, dataset)
    rounded = label.round()
    isin = lambda values: torch.isin(rounded, torch.tensor(values, dtype=rounded.dtype,  # noqa: E731
                                                           device=rounded.device))
    return isin(MYOCARDIUM), isin(SCAR)


scmod.decode_label = decode_cmr_multi


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def heart_centre(label: torch.Tensor) -> tuple[float, float] | None:
    """Центр bbox объединения по срезам области ЛЖ {1,2,3}, в пикселях исходника."""
    region = torch.isin(label.round(), torch.tensor(HEART, dtype=label.dtype,
                                                    device=label.device)).any(dim=0)
    ys, xs = torch.nonzero(region, as_tuple=True)
    if ys.numel() == 0:
        return None
    return float(ys.min() + ys.max()) / 2.0, float(xs.min() + xs.max()) / 2.0


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="каталог LGE_MULTI")
    parser.add_argument("--splits", default="SAX_TR,SAX_VAL")
    parser.add_argument("--out", default="outputs/external_peek/cmr_multi")
    args = parser.parse_args()

    cv = ROOT / "outputs" / "cv_freq"
    version = ROOT / "outputs" / "versions" / "v1_ens"
    config = load_config(ROOT / "configs" / "joint_physical.yaml")
    context = RunContext.create("cuda", config.seed, config.precision, False)
    device = context.device
    identity = json.loads((cv / "identity.json").read_text(encoding="utf-8"))
    geometry = {"roi_extent_mm": identity["roi_extent_mm"], "roi_size": config.data.roi_size,
                "full_extent_mm": identity["full_extent_mm"], "full_size": config.data.full_size,
                "percentile": (config.data.percentile_low, config.data.percentile_high),
                "roi_rule": "freq", "myo_mode": "myosegnet"}

    crops, cascades, fold_thresholds = [], [], []
    for fold in range(5):
        nets = build_models(config.model.channels, config.model.cbam_reduction,
                            config.model.num_classes, config.model.pde_steps,
                            config.model.crop_channels)
        for key in ("crop", "myo", "scar"):
            nets[key].load_state_dict(torch.load(cv / f"fold_{fold}" / "models" / f"{key}.pt",
                                                 map_location="cpu", weights_only=True))
            nets[key].to(device).eval()
        crops.append(nets["crop"])
        cascades.append({"myo": nets["myo"], "scar": nets["scar"]})
        fold_thresholds.append(json.loads((cv / f"fold_{fold}" / "thresholds.json")
                                          .read_text("utf-8")))
    thresholds = {k: float(np.mean([t[k] for t in fold_thresholds])) for k in ("myo", "scar")}

    # классификатор L2 версии v1_ens (обучен на OOF-компонентах), как в article_fig4
    from sklearn.linear_model import LogisticRegression
    choice = json.loads((version / "final_choices.json").read_text("utf-8"))["l2_A"]
    train = pd.read_csv(version / "components_oof.csv")
    x_train = train[list(FEATURES)].to_numpy(float)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std == 0] = 1.0
    classifier = LogisticRegression(C=choice["C"], max_iter=5000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        classifier.fit((x_train - mean) / std, train["is_true"].to_numpy(bool))

    root = Path(args.root)
    rows, keep_for_figure = [], {}
    for split in args.splits.split(","):
        for image_path in sorted((root / split / "image").glob("*.nii.gz")):
            case_id = image_path.name.replace(".nii.gz", "")
            record = SimpleNamespace(case_id=case_id, dataset="CMRMULTI", image=image_path,
                                     label=root / split / "anno" / image_path.name)
            patient, components, masks = describe_case(
                record, {"crop": crops}, thresholds, geometry, device, cascades=cascades,
                return_masks=True)
            labels = masks["labels"]
            kept_ids = []
            if components:
                frame = pd.DataFrame(components)
                prob = classifier.predict_proba(
                    (frame[list(FEATURES)].to_numpy(float) - mean) / std)[:, 1]
                kept_ids = frame.component[prob >= choice["t"]].tolist()
            scar_raw, scar_l2 = labels > 0, np.isin(labels, kept_ids)
            gt_scar, gt_myo, myo = masks["gt_scar"], masks["gt_myocardium"], masks["myocardium"]

            image, label, spacing = load_case(record, device)
            spacing = [float(s) for s in (list(spacing) + [1.0, 1.0, 1.0])[:3]]
            centre = locate_heart(image, spacing, crops, geometry["full_extent_mm"],
                                  geometry["full_size"], 0.5, geometry["percentile"], "freq")
            truth = heart_centre(label)
            error_mm = (float(np.hypot((centre[0] - truth[0]) * spacing[0],
                                       (centre[1] - truth[1]) * spacing[1]))
                        if truth else float("nan"))
            # диагностика: оракульный центр ROI (использует GT)
            oracle = predict_cascade(image, spacing, cascades, truth, geometry["roi_extent_mm"],
                                     geometry["roi_size"], geometry["percentile"])
            to_np = lambda t: t.permute(1, 2, 0).cpu().numpy()  # noqa: E731
            myo_or = to_np(oracle.myocardium) >= thresholds["myo"]
            scar_or = to_np(oracle.scar) >= thresholds["scar"]

            rows.append({
                "split": split, "case_id": case_id, "has_scar": bool(gt_scar.any()),
                "spacing": "x".join(f"{s:.2f}" for s in spacing),
                "fov_mm": f"{image.shape[-2] * spacing[0]:.0f}x{image.shape[-1] * spacing[1]:.0f}",
                "centre_error_mm": round(error_mm, 1),
                "dice_myo": dice(myo, gt_myo), "dice_scar_raw": dice(scar_raw, gt_scar),
                "dice_scar_l2": dice(scar_l2, gt_scar),
                "scar_pred_raw": bool(scar_raw.any()), "scar_pred_l2": bool(scar_l2.any()),
                "oracle_dice_myo": dice(myo_or, gt_myo), "oracle_dice_scar": dice(scar_or, gt_scar),
            })
            print(f"{case_id}: centre err {error_mm:5.1f} mm, myo {rows[-1]['dice_myo']:.3f} "
                  f"(oracle {rows[-1]['oracle_dice_myo']:.3f}), scar raw "
                  f"{rows[-1]['dice_scar_raw']:.3f} / L2 {rows[-1]['dice_scar_l2']:.3f}", flush=True)
            keep_for_figure[case_id] = {
                "image": to_np(image), "gt_myo": gt_myo, "gt_scar": gt_scar, "myo": myo,
                "scar": scar_l2, "unc": to_np(predict_cascade(
                    image, spacing, cascades, centre, geometry["roi_extent_mm"],
                    geometry["roi_size"], geometry["percentile"]).uncertainty),
                "centre": centre, "spacing": spacing}

    table = pd.DataFrame(rows)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "cases.csv", index=False)
    path, normal = table[table.has_scar], table[~table.has_scar]
    summary = {
        "note": "беглый просмотр, не предрегистрированная оценка; v1_ens как есть",
        "n": len(table), "n_scar": len(path), "n_no_scar": len(normal),
        "dice_myo_mean": round(table.dice_myo.mean(), 4),
        "dice_myo_median": round(table.dice_myo.median(), 4),
        "dice_scar_path_raw_mean": round(path.dice_scar_raw.mean(), 4),
        "dice_scar_all_l2_mean": round(table.dice_scar_l2.mean(), 4),
        "scar_detected_path_l2": f"{int(path.scar_pred_l2.sum())}/{len(path)}",
        "false_scar_no_scar_raw": f"{int(normal.scar_pred_raw.sum())}/{len(normal)}",
        "false_scar_no_scar_l2": f"{int(normal.scar_pred_l2.sum())}/{len(normal)}",
        "centre_error_mm_median": round(table.centre_error_mm.median(), 1),
        "detector_misses_gt20mm": int((table.centre_error_mm > 20).sum()),
        "oracle_roi_dice_myo_mean": round(table.oracle_dice_myo.mean(), 4),
        "oracle_roi_dice_scar_path_mean": round(path.oracle_dice_scar.mean(), 4),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # рисунок: правило выбора задано до просмотра — медиана Dice рубца (raw) среди случаев с
    # рубцом, худший по миокарду, первый случай без рубца
    picks = [path.iloc[(path.dice_scar_raw - path.dice_scar_raw.median()).abs().argsort()
                       .iloc[0]].case_id,
             table.loc[table.dice_myo.idxmin()].case_id]
    if len(normal):
        picks.append(normal.iloc[0].case_id)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    blue, orange = "#2a78d6", "#eb6834"
    fig, axes = plt.subplots(len(picks), 4, figsize=(7.6, 2.0 * len(picks)))
    for row, case_id in zip(np.atleast_2d(axes), picks):
        d = keep_for_figure[case_id]
        r = table.set_index("case_id").loc[case_id]
        s = (int(np.argmax(d["gt_scar"].sum(axis=(0, 1)))) if d["gt_scar"].any()
             else int(np.argmax(d["gt_myo"].sum(axis=(0, 1)))))
        img = d["image"][:, :, s]
        lo, hi = np.percentile(img, (1, 99))
        titles = (f"{case_id}, срез {s}", "эталон", "v1_ens (+L2)", "неопределённость u")
        for ax, title in zip(row, titles):
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(title, fontsize=7)
            ax.axis("off")
        row[0].plot([d["centre"][1]], [d["centre"][0]], "+", color="yellow", ms=8)
        for ax, m_myo, m_scar in ((row[1], d["gt_myo"], d["gt_scar"]),
                                  (row[2], d["myo"], d["scar"])):
            if m_myo[:, :, s].any():
                ax.contour(m_myo[:, :, s].astype(float), levels=[0.5], colors=[blue],
                           linewidths=0.8)
            overlay = np.ma.masked_where(~m_scar[:, :, s], np.ones_like(img))
            ax.imshow(overlay, cmap=matplotlib.colors.ListedColormap([orange]), alpha=0.55,
                      interpolation="nearest")
        row[2].set_title(f"v1_ens: миок. {r.dice_myo:.2f}, рубец {r.dice_scar_l2:.2f}",
                         fontsize=7)
        row[3].cla()
        row[3].axis("off")
        row[3].set_title("неопределённость u", fontsize=7)
        row[3].imshow(d["unc"][:, :, s], cmap="viridis")
    fig.savefig(out / "peek.png")
    print("figure:", out / "peek.png", "cases:", picks)


if __name__ == "__main__":
    main()
