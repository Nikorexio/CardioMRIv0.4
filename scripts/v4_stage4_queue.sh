#!/usr/bin/env bash
# Stage 4 queue (pre-registered in JOURNAL): waits for the three v4_base runs, then
# features (base) -> HNM retrain of ScarSegNet -> features (hnm) -> evaluate.  Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
until [ -f outputs/v4/cv_base_s2028/oof_scores.csv ]; do sleep 30; done
for s in 2026 2027 2028; do
  [ -f outputs/v4/scar_filter/base_s$s/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_base_s$s --out outputs/v4/scar_filter/base_s$s \
      >> outputs/v4/scar_filter_features.log 2>&1 || exit 1
done
for s in 2026 2027 2028; do
  $PY scripts/v4_cv.py --train-seed $s --reuse-from outputs/v4/cv_base_s$s --hnm-gamma 16 \
    --out outputs/v4/cv_hnm16_s$s >> outputs/v4/cv_hnm16_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_hnm16_s$s/STOP ] && exit 0
  [ -f outputs/v4/scar_filter/hnm_s$s/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_hnm16_s$s --out outputs/v4/scar_filter/hnm_s$s \
      >> outputs/v4/scar_filter_features.log 2>&1 || exit 1
done
$PY scripts/v4_scar_filter.py evaluate > outputs/v4/scar_filter_evaluate.log 2>&1 || exit 1
echo "stage4 queue done"
