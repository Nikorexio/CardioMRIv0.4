import sys
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiomri_gpu import paths  # noqa: E402
s = pd.read_csv(sys.argv[1]).fillna("")
s["ti_n"] = pd.to_numeric(s.ti, errors="coerce")
named = s[s.desc.str.startswith("LGE")]
cand = s[(s.desc == "") & s.ti_n.between(150, 400) & s.n.between(5, 30)]
show = pd.concat([named.assign(kind="named"), cand.assign(kind="unnamed")])
print("named LGE", len(named), "unnamed candidates", len(cand), "patients", cand.patient.nunique())
print(cand.groupby("pathology").patient.nunique().to_string())
root = paths.get("data_root") / "Sunnybrook"
items = list(show.itertuples())
cols = 8; rows = int(np.ceil(len(items) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
for ax in np.ravel(axes): ax.axis("off")
for ax, r in zip(np.ravel(axes), items):
    files = sorted((root / r.patient / r.series).glob("*.dcm"))
    img = sitk.GetArrayFromImage(sitk.ReadImage(str(files[len(files) // 2])))[0].astype(float)
    lo, hi = np.percentile(img, [1, 99.5]); ax.imshow(np.clip((img - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray")
    ax.set_title(f"{r.patient[3:8]} {r.series}\nTI{r.ti_n:.0f} n{r.n} {r.pathology.split()[-1][:6]}", fontsize=6)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=110)
show[["patient", "pathology", "series", "n", "ti", "kind"]].to_csv(sys.argv[3], index=False)
