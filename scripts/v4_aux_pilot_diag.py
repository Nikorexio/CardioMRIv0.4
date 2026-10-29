"""Stage 11a pilot gate failed -> diagnosis on the fold-0 VALIDATION patients only (no held-out patient is used).

Per validation patient: scar Dice of ``cv_nocmr_s2026`` (base) and ``cv_aux_s2026`` (aux channels on / zeroed at
inference), each at its own validation threshold and at the common base threshold.  Output:
``outputs/v4/aux_check/pilot_val.csv``.

    python -I scripts/v4_aux_pilot_diag.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu.aux_contrast import set_aux_contrast  # noqa: E402
from cardiomri_gpu.datasets import manifest_records  # noqa: E402
from cardiomri_gpu.scar_classifier import describe_case  # noqa: E402
from v4_cv import LGE, MANIFEST, detector  # noqa: E402
from v4_ensemble_oof import setup  # noqa: E402
from v4_scar_filter import load_fold  # noqa: E402

V4 = ROOT / "outputs/v4"


def dice(a, b) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def main() -> None:
    config, geometry, device = setup("cuda")
    index = {r.case_id: r for r in manifest_records(MANIFEST, roles=("cv",), datasets=LGE)}
    val = json.loads((V4 / "cv_aux_s2026/fold_0/split.json").read_text("utf-8"))["val"]
    crop = {"crop": detector(0, config, device)}
    base_thr = json.loads((V4 / "cv_nocmr_s2026/fold_0/thresholds.json").read_text("utf-8"))
    rows = {c: {"case_id": c, "dataset": index[c].dataset} for c in val}
    for name, run, aux, off in (("base", "cv_nocmr_s2026", False, False), ("aux", "cv_aux_s2026", True, False),
                                ("aux_off", "cv_aux_s2026", True, True)):
        set_aux_contrast(aux, inference_off=off)
        nets = load_fold(V4 / run, 0, config, device)
        own = json.loads((V4 / run / "fold_0/thresholds.json").read_text("utf-8"))
        for tag, thr in (("own", own), ("base_thr", base_thr)):
            for c in val:
                with torch.no_grad():
                    _, _, masks = describe_case(index[c], crop, {"myo": thr["myo"], "scar": thr["scar"]}, geometry,
                                                device, cascades=[{"myo": nets["myo"], "scar": nets["scar"]}],
                                                return_masks=True)
                rows[c][f"{name}_{tag}"] = dice(masks["labels"] > 0, masks["gt_scar"])
                if tag == "own":
                    rows[c][f"{name}_myo"] = dice(masks["myocardium"], masks["gt_myocardium"])
    set_aux_contrast(False)
    frame = pd.DataFrame(rows.values())
    out = V4 / "aux_check"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "pilot_val.csv", index=False)
    pd.set_option("display.width", 200)
    print(frame.round(3).to_string(index=False))
    path = frame.case_id.str.startswith("Case_P")
    print("EMIDEC Case_P mean:", frame[path].drop(columns=["case_id", "dataset"]).mean().round(3).to_dict())
    print("MyoPS mean:", frame[frame.dataset == "MyoPS"].drop(columns=["case_id", "dataset"]).mean().round(3).to_dict())


if __name__ == "__main__":
    main()
