#!/usr/bin/env bash
# Stage 11c (JOURNAL 2026-10-26): ScarSegNet loss variants T (transmural) and B (boundary band), MyoSegNet reused from
# cv_nocmr_s*; ensembles, filter comparison against ens3; AHA transmurality for trans_ens3. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for v in trans band; do
  if [ $v = trans ]; then FLAG="--transmural-weight 0.2"; else FLAG="--scar-band-ignore 1"; fi
  for s in 2026 2027 2028; do
    $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$s $FLAG \
      --out outputs/v4/cv_${v}_s$s >> outputs/v4/cv_${v}_s$s.console.log 2>&1 || exit 1
    [ -f outputs/v4/cv_${v}_s$s/STOP ] && exit 0
  done
  $PY scripts/v4_ensemble_oof.py features --ensemble ${v}_ens3 > outputs/v4/${v}_ensemble.log 2>&1 || exit 1
  $PY scripts/v4_ensemble_oof.py compare-pair --ensemble ${v}_ens3 --against ens3 >> outputs/v4/${v}_ensemble.log 2>&1 || exit 1
done
$PY scripts/v4_error_audit.py collect --ensemble trans_ens3 --save-masks > outputs/v4/trans_audit.log 2>&1 || exit 1
$PY scripts/v4_transmurality.py evaluate --ensemble trans_ens3 >> outputs/v4/trans_audit.log 2>&1 || exit 1
echo "11c queue done"
