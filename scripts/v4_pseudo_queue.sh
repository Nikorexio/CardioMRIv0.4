#!/usr/bin/env bash
# Stage 5d queue (JOURNAL 2026-10-17, pre-registration): pseudo-labels, students pu / pall, filter, comparison.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=".venv/Scripts/python.exe -I"
for S in 2027 2028; do
  [ -f outputs/v4/pseudo/s$S/summary.json ] || $PY scripts/v4_pseudo.py generate --train-seed $S
done
for S in 2026 2027 2028; do
  for V in pu pall; do
    T=target_u; [ $V = pall ] && T=target_all
    $PY scripts/v4_cv.py --train-seed $S --reuse-from outputs/v4/cv_nocmr_s$S --train-pool EMIDEC,MyoPS \
        --pseudo outputs/v4/pseudo/s$S --pseudo-target $T --out outputs/v4/cv_${V}_s$S \
        > outputs/v4/cv_${V}_s$S.console.log 2>&1
    [ -f outputs/v4/cv_${V}_s$S/oof_scores.csv ] || { echo "cv_${V}_s$S not finished"; exit 1; }
    [ -f outputs/v4/scar_filter/${V}_s$S/components_oof.csv ] || \
      $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_${V}_s$S --out outputs/v4/scar_filter/${V}_s$S \
        >> outputs/v4/scar_filter_${V}.log 2>&1
  done
done
for V in pu pall; do
  $PY scripts/v4_scar_filter.py evaluate-nocmr --variant $V >> outputs/v4/scar_filter_${V}.log 2>&1
done
$PY scripts/v4_compare_variants.py --reference nocmr --variants pu,pall --out outputs/v4/compare_pseudo/summary.json \
    > outputs/v4/compare_pseudo.log 2>&1
$PY scripts/v4_compare_variants.py --reference pall --variants pu --out outputs/v4/compare_pseudo/pu_vs_pall.json \
    >> outputs/v4/compare_pseudo.log 2>&1
echo "stage 5d queue done"
