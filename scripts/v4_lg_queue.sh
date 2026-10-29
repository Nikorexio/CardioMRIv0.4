#!/usr/bin/env bash
# Stage 11h-2 block B (JOURNAL 2026-10-26): grey-zone label noise (sd 0.16) x {std, edl} x 3 seeds, after block A;
# then masks + AHA for every single model of the study and the measurements. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
until grep -q "ls2 queue done" outputs/v4/ls2_queue.log 2>/dev/null; do sleep 60; done
for s in 2026 2027 2028; do
  for v in lg lgedl; do
    flag=""; [ $v = lgedl ] && flag="--edl"
    $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$s \
      --label-grey-sd 0.16 $flag --out outputs/v4/cv_${v}_s$s >> outputs/v4/cv_${v}_s$s.console.log 2>&1 || exit 1
    [ -f outputs/v4/cv_${v}_s$s/STOP ] && exit 0
  done
done
for v in nocmr edl ls2 ls2edl ls4 ls4edl lg lgedl; do
  for s in 2026 2027 2028; do
    e=single_cv_${v}_s$s
    [ -f outputs/v4/transmurality/$e/segments.csv ] && continue
    $PY scripts/v4_error_audit.py collect --ensemble $e --save-masks >> outputs/v4/lg_audit.log 2>&1 || exit 1
    $PY scripts/v4_transmurality.py evaluate --ensemble $e >> outputs/v4/lg_audit.log 2>&1 || exit 1
  done
done
$PY scripts/v4_ambiguity_params2.py > outputs/v4/ambiguity_params2.log 2>&1 || exit 1
echo "lg queue done"
