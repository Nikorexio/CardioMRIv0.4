#!/usr/bin/env bash
# Stage 9a queue (JOURNAL 2026-10-18): scar-weighted MyoSegNet (weight 5) + ScarSegNet, 3 seeds; filter, ensemble,
# paired comparison with ens3, error audit of the ensemble.  Resumable: finished folds / outputs are skipped.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=".venv/Scripts/python.exe -I"
for S in 2026 2027 2028; do
  [ -f outputs/v4/cv_myow5_s$S/oof_scores.csv ] || \
    $PY scripts/v4_cv.py --train-seed $S --train-pool EMIDEC,MyoPS --myo-scar-weight 5 \
        --out outputs/v4/cv_myow5_s$S >> outputs/v4/cv_myow5_s$S.console.log 2>&1
  [ -f outputs/v4/cv_myow5_s$S/oof_scores.csv ] || { echo "cv_myow5_s$S not finished"; exit 1; }
  [ -f outputs/v4/scar_filter/myow5_s$S/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_myow5_s$S --out outputs/v4/scar_filter/myow5_s$S \
      >> outputs/v4/scar_filter_myow5.log 2>&1
done
$PY scripts/v4_scar_filter.py evaluate-nocmr --variant myow5 >> outputs/v4/scar_filter_myow5.log 2>&1
$PY scripts/v4_ensemble_oof.py features --ensemble myow5_ens3 >> outputs/v4/myow5_ensemble.log 2>&1
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble myow5_ens3 --against ens3 >> outputs/v4/myow5_ensemble.log 2>&1
$PY scripts/v4_compare_variants.py --reference nocmr --variants myow5 --out outputs/v4/compare_myow5/summary.json \
    > outputs/v4/compare_myow5.log 2>&1
$PY scripts/v4_error_audit.py collect --ensemble myow5_ens3 --save-masks > outputs/v4/error_audit_myow5.log 2>&1
$PY scripts/v4_error_audit.py report --ensemble myow5_ens3 >> outputs/v4/error_audit_myow5.log 2>&1
$PY scripts/v4_error_audit.py junction --ensemble myow5_ens3 >> outputs/v4/error_audit_myow5.log 2>&1
echo "stage 9a queue done"
