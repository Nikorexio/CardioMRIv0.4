"""Stage 11h-2 (descriptive): how many scar labels each noise type changes (seed 2026, original grid, 79 pathological).

    python -I scripts/v4_label_noise_size.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cardiomri_gpu import label_noise  # noqa: E402
from cardiomri_gpu.datasets import class_target, load_case, manifest_records  # noqa: E402
from v4_cv import MANIFEST  # noqa: E402

LEVELS = {"ls2": (1.46, 0.0), "ls4": (2.9, 0.0), "lg": (0.0, 0.16)}


def main() -> None:
    out = {k: [] for k in LEVELS}
    for record in manifest_records(MANIFEST, roles=("cv",), datasets=("EMIDEC", "MyoPS")):
        if not record.has_scar:
            continue
        image, label, spacing = load_case(record, "cpu")
        classes = class_target(label, record.dataset)
        scar = (classes == 2).numpy()
        for name, (sd, grey) in LEVELS.items():
            label_noise.set_label_shift(sd, 2026)
            label_noise.set_label_grey(grey, 2026)
            new = (label_noise.shift_classes(classes, spacing, record.case_id, image) == 2).numpy()
            out[name].append([float((new.sum() - scar.sum()) / scar.sum()), float((new ^ scar).sum() / scar.sum())])
    label_noise.set_label_shift(0.0)
    label_noise.set_label_grey(0.0)
    report = {k: {"n": len(v), "mean_abs_volume_change": round(float(np.mean(np.abs(np.array(v)[:, 0]))), 3),
                  "volume_change_sd": round(float(np.std(np.array(v)[:, 0])), 3),
                  "mean_changed_share": round(float(np.mean(np.array(v)[:, 1])), 3)} for k, v in out.items()}
    path = ROOT / "outputs/v4/ambiguity_params2/noise_size.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
