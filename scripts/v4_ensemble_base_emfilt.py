"""Stage 5f-c: base_ens3 with the L2 filter trained on EMIDEC + MyoPS components only (JOURNAL 2026-10-17)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v4_ensemble_oof as e  # noqa: E402
from cardiomri_gpu.checkpoint import atomic_write_json  # noqa: E402
from cardiomri_gpu.scar_classifier import patient_dice  # noqa: E402


def main() -> None:
    tables = {"base_ens3_emfilt": e.ensemble_table("base_ens3"), "base_ens3_all": e.base_ensemble_table(),
              "ens3": e.ensemble_table("ens3")}
    result = {"means": {}, "paired": {}, "oracle": {}}
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("EMIDEC", ["EMIDEC"]),
                             ("MyoPS", ["MyoPS"]), ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        sub = {n: t[t.dataset.isin(datasets)] for n, t in tables.items()}
        result["means"][cohort] = {n: e.summary(t) for n, t in sub.items()}
        for ref in ("ens3", "base_ens3_all"):
            result["paired"][f"{cohort}: base_ens3_emfilt-{ref}"] = e.paired(sub["base_ens3_emfilt"], sub[ref])
    # diagnostic ceiling of any filter on the base_ens3 components (uses ground truth; not a result)
    p = pd.read_csv(e.OUT / "base_ens3" / "patients_oof.csv")
    c = pd.read_csv(e.OUT / "base_ens3" / "components_oof.csv")
    for cohort, datasets in (("EMIDEC+MyoPS", ["EMIDEC", "MyoPS"]), ("CMR-MULTI-LGE", ["CMR-MULTI-LGE"])):
        pp = p[p.dataset.isin(datasets)].reset_index(drop=True)
        cc = c[c.dataset.isin(datasets)].reset_index(drop=True)
        result["oracle"][cohort] = round(float(patient_dice(cc, pp, cc.is_true.to_numpy(bool)).mean()), 4)
    atomic_write_json(result, e.OUT / "summary_base_emfilt.json")
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
