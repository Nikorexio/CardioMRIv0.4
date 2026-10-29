#!/usr/bin/env bash
# Stage 7b queue (JOURNAL 2026-10-17, pre-registration): ScarSegNet without PDE / with fixed PDE, filter, ensembles.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=".venv/Scripts/python.exe -I"
for S in 2026 2027 2028; do
  for V in pde0 pdefix; do
    FLAG="--pde-steps 0"; [ $V = pdefix ] && FLAG="--pde-fixed"
    $PY scripts/v4_cv.py --train-seed $S --reuse-from outputs/v4/cv_nocmr_s$S --train-pool EMIDEC,MyoPS $FLAG \
        --out outputs/v4/cv_${V}_s$S > outputs/v4/cv_${V}_s$S.console.log 2>&1
    [ -f outputs/v4/cv_${V}_s$S/oof_scores.csv ] || { echo "cv_${V}_s$S not finished"; exit 1; }
    [ -f outputs/v4/scar_filter/${V}_s$S/components_oof.csv ] || \
      $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_${V}_s$S --out outputs/v4/scar_filter/${V}_s$S \
        >> outputs/v4/scar_filter_${V}.log 2>&1
  done
done
for V in pde0 pdefix; do
  $PY scripts/v4_scar_filter.py evaluate-nocmr --variant $V >> outputs/v4/scar_filter_${V}.log 2>&1
  $PY scripts/v4_ensemble_oof.py features --ensemble ${V}_ens3 >> outputs/v4/pde_ensembles.log 2>&1
done
$PY scripts/v4_compare_variants.py --reference nocmr --variants pde0,pdefix --out outputs/v4/compare_pde/summary.json \
    > outputs/v4/compare_pde.log 2>&1
echo "stage 7b queue done"
