"""Build the self-contained historical roadmap page (history/roadmap/index.html) from evaluator outputs and case figures."""
import base64
import json
from pathlib import Path

import pandas as pd

SCI = Path("D:/Science")
H = SCI / "CardioMRIHistory"
EV = {"v032": H / "outputs/eval/v032_v1_s2026", "v04": SCI / "CardioMRIFRONTIER/outputs/eval/v04_ens3",
      "v04edl": H / "outputs/eval/v04_edl_ens3", "fr": SCI / "CardioMRIFRONTIER/outputs/eval/fr3m_m1f_splitD"}
S = {k: json.load(open(v / "summary.json", encoding="utf-8"))["EMIDEC+MyoPS"] for k, v in EV.items()}

gens = [
    {"id": "v032", "name": "v0.3.2", "cfg": "v1 (seed 2026)", "s": S["v032"], "u": S["v032"]},
    {"id": "v04", "name": "v0.4", "cfg": "ens3 + u из edl_ens3", "s": S["v04"], "u": S["v04edl"]},
    {"id": "fr", "name": "FRONTIER", "cfg": "m1f-D (Дирихле + нечёткая ДШ)", "s": S["fr"], "u": S["fr"]},
]
metrics = [
    ("Dice миокарда", lambda g: g["s"]["dice_myo"], 3, "выше — лучше"),
    ("HD95 миокарда, мм", lambda g: g["s"]["hd95_myo"], 2, "ниже — лучше"),
    ("Dice рубца у патологических (до фильтра)", lambda g: g["s"]["dice_scar_path_raw"], 3, "выше — лучше"),
    ("Dice рубца по всем + L2", lambda g: g["s"]["dice_scar_all_l2"], 3, "выше — лучше"),
    ("Нормы с ложным рубцом до фильтра, из 26", lambda g: round(g["s"]["fp_rate_normals_raw"] * 26), 0, "ниже — лучше"),
    ("Модуль ошибки объёма рубца, мл", lambda g: g["s"]["vol_abs_err_ml"], 1, "ниже — лучше"),
    ("ECE вероятности рубца", lambda g: g["u"]["ece_p_scar"], 3, "ниже — лучше"),
    ("AUROC неопределённости для ошибок", lambda g: g["u"]["auroc_u_error"], 2, "0.5 — шум"),
]
mrows = [{"m": m, "d": d, "note": n, "v": [round(f(g), d) for g in gens]} for m, f, d, n in metrics]

fr = pd.read_csv(SCI / "CardioMRIFRONTIER/outputs/fr3m/cover/intervals.csv").set_index("case_id")
v2 = pd.read_csv(SCI / "CardioMRIFRONTIERv2/outputs/wp/c3w_intervals.csv").set_index("case_id")
ivs = []
for c in fr.index:
    if c in v2.index:
        ivs.append({"c": c, "ds": fr.loc[c, "dataset"], "gt": round(float(fr.loc[c, "v"]), 1),
                    "hat": round(float(v2.loc[c, "vhat"]), 1),
                    "a": [round(float(fr.loc[c, "B0+C3_lo"]), 1), round(float(fr.loc[c, "B0+C3_hi"]), 1)],
                    "b": [round(float(v2.loc[c, "lo"]), 1), round(float(v2.loc[c, "hi"]), 1)]})
ivs.sort(key=lambda r: r["gt"])

picks = json.load(open(H / "outputs/roadmap/picks.json", encoding="utf-8"))["picks"]
why = {"A": "типичный EMIDEC: Dice рубца FRONTIER ближе всех к медиане патологических EMIDEC",
       "B": "типичный MyoPS: то же правило внутри MyoPS",
       "C": "норма EMIDEC, у которой v1 ставил ложный рубец: его снимает фильтр L2 во всех версиях",
       "D": "наибольший рост Dice рубца от v0.3.2 к FRONTIER (максимум, не типичный случай)",
       "E": "наибольшее падение Dice рубца от v0.3.2 к FRONTIER (обратная сторона)"}
cases = []
for t, c in picks.items():
    img = next((H / "outputs/roadmap").glob(f"case_{t}_*.png"))
    from PIL import Image
    import io
    im = Image.open(img).convert("RGB")
    im.thumbnail((1400, 1400))
    buf = io.BytesIO(); im.save(buf, "WEBP", quality=82, method=6)
    b64 = base64.b64encode(buf.getvalue()).decode()
    row = next((r for r in ivs if r["c"] == c), None)
    v2r = v2.loc[c] if c in v2.index else None
    cases.append({"t": t, "c": c, "why": why[t], "img": b64,
                  "iv": row or ({"c": c, "gt": float(v2r.v), "hat": round(float(v2r.vhat), 1), "a": None,
                                 "b": [round(float(v2r.lo), 1), round(float(v2r.hi), 1)]} if v2r is not None else None)})

tpl = (H / "scripts/roadmap_template.html").read_text(encoding="utf-8")
data = {"gens": [{"name": g["name"], "cfg": g["cfg"]} for g in gens], "metrics": mrows, "ivs": ivs, "cases": cases}
out = H / "history/roadmap"
out.mkdir(parents=True, exist_ok=True)
(out / "index.html").write_text(tpl.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
print("written", (out / "index.html").stat().st_size, len(ivs))
