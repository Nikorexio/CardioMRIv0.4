#!/usr/bin/env bash
# Stage 7c queue (JOURNAL 2026-10-17/18): ScarSegNet with the evidential loss, filter, ensemble, calibration report.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=".venv/Scripts/python.exe -I"
for S in 2026 2027 2028; do
  $PY scripts/v4_cv.py --train-seed $S --reuse-from outputs/v4/cv_nocmr_s$S --train-pool EMIDEC,MyoPS --edl \
      --out outputs/v4/cv_edl_s$S >> outputs/v4/cv_edl_s$S.console.log 2>&1
  [ -f outputs/v4/cv_edl_s$S/oof_scores.csv ] || { echo "cv_edl_s$S not finished"; exit 1; }
  [ -f outputs/v4/scar_filter/edl_s$S/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_edl_s$S --out outputs/v4/scar_filter/edl_s$S \
      >> outputs/v4/scar_filter_edl.log 2>&1
done
$PY scripts/v4_scar_filter.py evaluate-nocmr --variant edl >> outputs/v4/scar_filter_edl.log 2>&1
$PY scripts/v4_ensemble_oof.py features --ensemble edl_ens3 >> outputs/v4/edl_ensemble.log 2>&1
$PY scripts/v4_compare_variants.py --reference nocmr --variants edl --out outputs/v4/compare_edl/summary.json \
    > outputs/v4/compare_edl.log 2>&1
$PY scripts/v4_calibration.py collect --family edl > outputs/v4/calibration_edl.log 2>&1
$PY scripts/v4_calibration.py report --family edl >> outputs/v4/calibration_edl.log 2>&1
echo "stage 7c queue done"
