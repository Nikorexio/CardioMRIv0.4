import csv, sys
from pathlib import Path
import SimpleITK as sitk
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cardiomri_gpu import paths  # noqa: E402
root = paths.get("data_root") / "Sunnybrook"
patho = {r["PatientID"]: r["Pathology"] for r in csv.DictReader(open(root / "scd_patientdata.csv", encoding="utf-8-sig"))}
TAGS = {"desc": "0008|103e", "protocol": "0018|1030", "seqname": "0018|0024", "ti": "0018|0082", "scan": "0018|0020"}
rows = []
for patient in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("SCD")):
    for series in sorted(s for s in patient.iterdir() if s.is_dir()):
        files = sorted(series.glob("*.dcm"))
        if not files:
            continue
        r = sitk.ImageFileReader(); r.SetFileName(str(files[0])); r.LoadPrivateTagsOff(); r.ReadImageInformation()
        get = lambda t: r.GetMetaData(t).strip() if r.HasMetaDataKey(t) else ""
        rows.append({"patient": patient.name, "pathology": patho.get(patient.name, ""), "series": series.name,
                     "n": len(files), **{k: get(t) for k, t in TAGS.items()}, "size": "x".join(map(str, r.GetSize()[:2]))})
out = Path(sys.argv[1]); w = csv.DictWriter(open(out, "w", newline="", encoding="utf-8"), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "series")
