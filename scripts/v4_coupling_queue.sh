#!/usr/bin/env bash
# Stage 5a coupling ablation, screening on one seed (JOURNAL 2026-10-17). Resumable.
# usage: bash scripts/v4_coupling_queue.sh SEED "k1:none k2:crossfit k3:dilate"
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
SEED=${1:-2026}
for pair in ${2:-k1:none k2:crossfit k3:dilate}; do
  name=${pair%%:*}; mode=${pair##*:}
  $PY scripts/v4_cv.py --train-seed $SEED --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$SEED \
    --coupling $mode --out outputs/v4/cv_${name}_s$SEED >> outputs/v4/cv_${name}_s$SEED.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_${name}_s$SEED/STOP ] && exit 0
  [ -f outputs/v4/scar_filter/${name}_s$SEED/components_oof.csv ] || \
    $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_${name}_s$SEED --out outputs/v4/scar_filter/${name}_s$SEED \
      >> outputs/v4/scar_filter_features.log 2>&1 || exit 1
  $PY scripts/v4_scar_filter.py evaluate-nocmr --variant $name --seeds $SEED \
    > outputs/v4/scar_filter_${name}_s$SEED.log 2>&1 || exit 1
done
echo "coupling queue done"
