#!/usr/bin/env bash
# Stage 11e (JOURNAL 2026-10-26): ScarSegNet with the 7c evidential objective on a soft scar-contour target (sigma 1 px),
# MyoSegNet reused from cv_nocmr_s*; dsoft_ens3 against ens3 and edl_ens3; masks + AHA; ambiguity band. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for s in 2026 2027 2028; do
  $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$s --dsoft \
    --out outputs/v4/cv_dsoft_s$s >> outputs/v4/cv_dsoft_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_dsoft_s$s/STOP ] && exit 0
done
$PY scripts/v4_ensemble_oof.py features --ensemble dsoft_ens3 > outputs/v4/dsoft_ensemble.log 2>&1 || exit 1
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble dsoft_ens3 --against ens3 >> outputs/v4/dsoft_ensemble.log 2>&1 || exit 1
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble dsoft_ens3 --against edl_ens3 >> outputs/v4/dsoft_ensemble.log 2>&1 || exit 1
$PY scripts/v4_error_audit.py collect --ensemble dsoft_ens3 --save-masks > outputs/v4/dsoft_audit.log 2>&1 || exit 1
$PY scripts/v4_transmurality.py evaluate --ensemble dsoft_ens3 >> outputs/v4/dsoft_audit.log 2>&1 || exit 1
$PY scripts/v4_dsoft_band.py > outputs/v4/dsoft_band.log 2>&1 || exit 1
echo "dsoft queue done"
