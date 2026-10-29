#!/usr/bin/env bash
# Ablation "v4 without CMR-MULTI" (JOURNAL 2026-10-16): 3 seeds -> features -> filter evaluation. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for s in 2026 2027 2028; do
  $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --out outputs/v4/cv_nocmr_s$s \
    >> outputs/v4/cv_nocmr_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_nocmr_s$s/STOP ] && exit 0
  [ -f outputs/v4/scar_filter/nocmr_s$s/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_nocmr_s$s --out outputs/v4/scar_filter/nocmr_s$s \
      >> outputs/v4/scar_filter_features.log 2>&1 || exit 1
done
$PY scripts/v4_scar_filter.py evaluate-nocmr > outputs/v4/scar_filter_nocmr.log 2>&1 || exit 1
echo "nocmr queue done"
