"""All-slice views of selected training-pool cases with every label class contoured (stage 1 audit).

    python -I scripts/v4_audit_cases.py CASE_ID [CASE_ID ...] [--out outputs/v4/audit/cases]

Only manifest roles ``cv``/``aux``/``excluded`` are rendered; test and external cases are refused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardiomri_gpu.datasets import load_case, manifest_records  # noqa: E402

COLOURS = {1: "deepskyblue", 2: "lime", 3: "red", 4: "orange", 200: "lime", 500: "deepskyblue",
           600: "orange", 1220: "yellow", 2221: "red"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "outputs/v4/audit/cases"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = {r.case_id: r for r in manifest_records(ROOT / "data/v4_manifest.csv",
                                                      roles=("cv", "aux", "excluded"))}
    for cid in args.cases:
        if cid not in records:
            print(f"{cid}: not in the training pool -- skipped")
            continue
        image, label, spacing = load_case(records[cid])
        image, label = image.numpy(), np.rint(label.numpy()).astype(int)
        n = image.shape[0]
        fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.6), squeeze=False)
        for k in range(n):
            a = axes[0, k]
            lo, hi = np.percentile(image[k], [1, 99])
            a.imshow(image[k], cmap="gray", vmin=lo, vmax=hi)
            for value in np.unique(label[k]):
                if value:
                    a.contour(label[k] == value, levels=[0.5], colors=COLOURS.get(value, "white"),
                              linewidths=0.5)
            a.set_title(f"{k}: " + " ".join(map(str, np.unique(label[k])[1:])), fontsize=6)
            a.axis("off")
        fig.suptitle(f"{cid}  spacing {tuple(round(float(s), 3) for s in spacing)}  "
                     "(синий LV, зелёный миокард, красный рубец, оранжевый RV)", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"{cid}.png", dpi=120)
        plt.close(fig)
        print(f"{cid}: {n} slices")


if __name__ == "__main__":
    main()
