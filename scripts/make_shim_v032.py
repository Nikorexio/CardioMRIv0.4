"""Shim of v0.3.2 cv_freq (v1 recipe, seed 2026, EMIDEC+MyoPS) in the layout of the FRONTIER evaluator.

Read-only towards v0.3.2: copies weights / thresholds, rewrites split.json to the v0.4 key 'heldout'.
"""
import json, shutil, sys
from pathlib import Path
src = Path(r"D:/Science/CardioMRIv0.3.2/outputs/cv_freq")
dst = Path(sys.argv[1])
det = dst.parent / "v032_detector"
for k in range(5):
    f = src / f"fold_{k}"
    (dst / f"fold_{k}" / "models").mkdir(parents=True, exist_ok=True)
    (det / f"fold_{k}").mkdir(parents=True, exist_ok=True)
    for m in ("myo.pt", "scar.pt"):
        shutil.copy2(f / "models" / m, dst / f"fold_{k}" / "models" / m)
    shutil.copy2(f / "models" / "crop.pt", det / f"fold_{k}" / "crop.pt")
    shutil.copy2(f / "thresholds.json", dst / f"fold_{k}" / "thresholds.json")
    s = json.loads((f / "split.json").read_text("utf-8"))
    s["heldout"] = s.get("heldout_emidec", []) + s.get("heldout_myops", [])
    (dst / f"fold_{k}" / "split.json").write_text(json.dumps(s, indent=1), "utf-8")
ident = json.loads((src / "identity.json").read_text("utf-8"))
ident.update(pool=["EMIDEC", "MyoPS"], pad_mode="zeros", source=str(src))
(dst / "identity.json").write_text(json.dumps(ident, indent=1), "utf-8")
print("ok", dst, det)
