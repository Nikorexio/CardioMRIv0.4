"""Stage 10c-e: does the wall-thickness rule of item 3 ("wall thinner than its neighbours + bright tissue inside")
mark the transmural segments the system under-estimates?  Diagnostic, CPU only.

Protocol: JOURNAL.md, "10c-e — диагностика «подписи» для п. 3; ПРОТОКОЛ до расчёта".

    python -I scripts/v4_endo_signature.py   -> outputs/v4/transmurality/signature/{segments.csv, report.json}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import aha  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.datasets import load_case, set_pad_mode  # noqa: E402
import v4_transmurality as vt  # noqa: E402

OUT = vt.OUT / "signature"
THIN, RAY_SHARE = 0.75, 0.25
NEIGHBOUR_DEG = (30.0, 90.0)


def ray_profile(frame, image: np.ndarray, gt_myo: np.ndarray) -> dict:
    n = len(frame.r_endo)
    ang = 2 * math.pi * np.arange(n) / n
    sin, cos = np.sin(ang), np.cos(ang)
    cy, cx = frame.centre
    h = frame.r_epi - frame.r_endo
    lo, hi = (int(round(d / 360 * n)) for d in NEIGHBOUR_DEG)
    offs = np.concatenate([np.arange(lo, hi + 1), -np.arange(lo, hi + 1)])
    h_n = np.median(h[(np.arange(n)[:, None] + offs[None, :]) % n], axis=1)
    deficit = np.maximum(h_n - h, 0.0)
    depth = np.maximum(2.0, deficit)
    t = np.linspace(0.0, 1.0, 8)
    r_in = frame.r_endo[:, None] - 0.5 - t[None, :] * (depth[:, None] - 0.5)
    r_in = np.clip(r_in, 0.0, None)
    inward = ndimage.map_coordinates(image, [cy + r_in * sin[:, None], cx + r_in * cos[:, None]], order=1,
                                     mode="nearest").mean(axis=1)
    r_b = t[None, :] * 0.5 * frame.r_endo[:, None]
    blood = float(ndimage.map_coordinates(image, [cy + r_b * sin[:, None], cx + r_b * cos[:, None]], order=1,
                                          mode="nearest").mean())
    radii = np.arange(0.0, frame.r_epi.max() + 10.0, 0.5)
    hit = ndimage.map_coordinates(gt_myo.astype(np.float32), [cy + radii[None, :] * sin[:, None],
                                                              cx + radii[None, :] * cos[:, None]], order=0) > 0.5
    r_ref = np.where(hit.any(axis=1), radii[np.argmax(hit, axis=1)], np.nan)
    return {"sig": (h < THIN * h_n) & (inward > blood), "d_endo_px": frame.r_endo - r_ref}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import scar_classifier as sc
    from cardiomri_gpu.scar_classifier import FEATURES
    from v4_scar_filter import outer_keep
    pts = pd.read_csv(vt.AUDIT / "patients.csv")
    comps = pd.read_csv(vt.AUDIT / "components_ens3.csv")
    sc.COLUMNS = list(FEATURES)
    keep, _ = outer_keep(comps, pts, "l2_A")
    kept = comps[keep].groupby("case_id")["component"].apply(list).to_dict()
    points = json.loads((vt.OUT / "points.json").read_text("utf-8"))
    main_seg = pd.read_csv(vt.OUT / "segments.csv")
    main_seg = main_seg[main_seg.variant == "primary"].set_index(["case_id", "segment"])
    recs = vt.records()
    set_pad_mode("masked")
    rows = []
    for r in pts.itertuples():
        z = np.load(vt.AUDIT / "masks" / f"{r.case_id}.npz")
        mv = lambda a: np.moveaxis(a, -1, 0)  # noqa: E731
        labels, myo, gt_myo = mv(z["labels"]), mv(z["myo"]), mv(z["gt_myo"])
        scar = np.isin(labels, kept.get(r.case_id, []))
        image, _, spacing = load_case(recs[r.case_id], "cpu")
        image = image.numpy()
        est = {int(k): v["points"] for k, v in points[r.case_id]["seeds"]["2026"]["est"].items()}
        frames = vt.frames_of(myo | scar)
        levels = vt.levels_of(frames, myo | scar)
        angles = vt.angles_for(frames, est)
        acc: dict[int, dict[str, list]] = {}
        for s, level in levels.items():
            f = frames[s]
            if f is None or s not in angles:
                continue
            ant, inf = aha.name_points(*angles[s])
            seg = aha.ray_segments(ant, inf, level, len(f.r_endo))
            prof = ray_profile(f, image[s], gt_myo[s])
            for g in np.unique(seg):
                a = acc.setdefault(int(g), {"sig": [], "d": []})
                a["sig"].append(prof["sig"][seg == g])
                a["d"].append(prof["d_endo_px"][seg == g])
        for g, a in acc.items():
            if (r.case_id, g) not in main_seg.index:
                continue
            m = main_seg.loc[(r.case_id, g)]
            d = np.concatenate(a["d"])
            rows.append({"case_id": r.case_id, "dataset": r.dataset, "segment": g, "t_ref": m.t_ref, "t_pred": m.t_pred,
                         "sig_share": float(np.concatenate(a["sig"]).mean()),
                         "d_endo_mm": float(np.nanmedian(d) * spacing[0]) if np.isfinite(d).any() else np.nan})
    t = pd.DataFrame(rows)
    t["group"] = np.select([(t.t_ref > 0.5) & (t.t_pred <= 0.5), (t.t_ref > 0.5) & (t.t_pred > 0.5), t.t_ref < 0.01],
                           ["missed", "hit", "healthy"], "other")
    t["signature"] = t.sig_share >= RAY_SHARE
    t.to_csv(OUT / "segments.csv", index=False)
    groups = {}
    for gname, g in t.groupby("group"):
        groups[gname] = {"segments": int(len(g)), "signature_rate": round(float(g.signature.mean()), 3),
                         "sig_share_median": round(float(g.sig_share.median()), 3),
                         "d_endo_mm_median": round(float(g.d_endo_mm.median()), 2),
                         "d_endo_mm_q25_q75": [round(float(g.d_endo_mm.quantile(q)), 2) for q in (0.25, 0.75)]}
    rule = {"missed_rate_ge_0.40": groups["missed"]["signature_rate"] >= 0.40,
            "healthy_rate_le_0.10": groups["healthy"]["signature_rate"] <= 0.10}
    rule["item3_worth_it"] = all(rule.values())
    report = {"groups": groups, "rule": rule,
              "by_dataset": {ds: {gn: round(float(g.signature.mean()), 3) for gn, g in d.groupby("group")}
                             for ds, d in t.groupby("dataset")}}
    atomic_write_json(report, OUT / "report.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
