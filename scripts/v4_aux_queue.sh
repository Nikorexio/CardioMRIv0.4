#!/usr/bin/env bash
# Stage 11a (JOURNAL 2026-10-26): MyoPS C0 / T2 as extra input channels -> cv_aux_s* -> aux_ens3 against ens3;
# control aux_off_ens3 (same models, channels zeroed at inference); masks + AHA transmurality for aux_ens3. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for s in 2026 2027 2028; do
  $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --aux-contrast \
    --out outputs/v4/cv_aux_s$s >> outputs/v4/cv_aux_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_aux_s$s/STOP ] && exit 0
done
for e in aux_ens3 aux_off_ens3; do
  $PY scripts/v4_ensemble_oof.py features --ensemble $e > outputs/v4/${e}.log 2>&1 || exit 1
done
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble aux_ens3 --against ens3 >> outputs/v4/aux_ens3.log 2>&1 || exit 1
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble aux_ens3 --against aux_off_ens3 >> outputs/v4/aux_off_ens3.log 2>&1 || exit 1
$PY scripts/v4_error_audit.py collect --ensemble aux_ens3 --save-masks > outputs/v4/aux_audit.log 2>&1 || exit 1
$PY scripts/v4_transmurality.py evaluate --ensemble aux_ens3 >> outputs/v4/aux_audit.log 2>&1 || exit 1
echo "aux queue done"
