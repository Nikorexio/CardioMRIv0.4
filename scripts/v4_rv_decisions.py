"""Stage 10b: EMIDEC review decisions (``decisions.csv``) -> point annotations (``annotations.csv``).

``decisions.csv`` (case_id, decision), one row per EMIDEC cv patient, decision for the 3 rendered slices:
  ``accept`` / ``skip``             -- all slices;
  ``accept:S;skip:S;fix:S:y1 x1 y2 x2`` -- per slice S (ROI pixel coordinates of the two insertion points, spaces);
  slices not listed in a per-slice decision are skipped.
Model points come from ``model.json`` (model A seed 2026); ``meta.json`` lists the rendered slices.

    python -I scripts/v4_rv_decisions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "outputs/v4/rv_points/emidec"


def main() -> None:
    meta = {m["case_id"]: m for m in json.loads((FOLDER / "meta.json").read_text("utf-8"))}
    model = {(m["case_id"], m["slice"]): m for m in json.loads((FOLDER / "model.json").read_text("utf-8"))}
    dec = pd.read_csv(FOLDER / "decisions.csv", dtype=str)
    rows, counts = [], {"accept": 0, "fix": 0, "skip": 0}
    for r in dec.itertuples():
        slices = meta[r.case_id]["slices"]
        text = r.decision.strip()
        if text in ("accept", "skip"):
            per = {s: (text, None) for s in slices}
        else:
            per = {s: ("skip", None) for s in slices}
            for part in text.split(";"):
                kind, rest = part.split(":", 1)
                if kind == "fix":
                    s, coords = rest.split(":")
                    per[int(s)] = ("fix", [float(v) for v in coords.split()])
                else:
                    per[int(rest)] = (kind, None)
        for s, (kind, coords) in per.items():
            counts[kind] += 1
            if kind == "skip":
                rows.append({"case_id": r.case_id, "slice": s, "y1": "skip"})
                continue
            if kind == "accept":
                pts = model[(r.case_id, s)]["points"]
                if pts is None:
                    raise SystemExit(f"{r.case_id} slice {s}: accepted but the model has no points")
                coords = [pts[0][0], pts[0][1], pts[1][0], pts[1][1]]
            rows.append({"case_id": r.case_id, "slice": s, "y1": round(coords[0], 1), "x1": round(coords[1], 1),
                         "y2": round(coords[2], 1), "x2": round(coords[3], 1), "kind": kind})
    pd.DataFrame(rows).to_csv(FOLDER / "annotations.csv", index=False)
    missing = sorted(set(meta) - set(dec.case_id))
    print(f"{len(dec)} patients, slices: {counts}; skip rate {counts['skip'] / max(1, sum(counts.values())):.2f}; "
          f"patients without a decision: {len(missing)}")


if __name__ == "__main__":
    main()
