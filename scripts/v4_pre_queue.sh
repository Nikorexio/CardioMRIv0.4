#!/usr/bin/env bash
# Stage 11b (JOURNAL 2026-10-26): cine pre-training of MyoSegNet per seed -> cv_pre_s* (nocmr recipe) -> pre_ens3. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for s in 2026 2027 2028; do
  $PY scripts/v4_pretrain_myo.py --seed $s >> outputs/v4/pretrain_myo_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/pretrain_myo/s$s/STOP ] && exit 0
  $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --init-myo outputs/v4/pretrain_myo/s$s \
    --out outputs/v4/cv_pre_s$s >> outputs/v4/cv_pre_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_pre_s$s/STOP ] && exit 0
done
$PY scripts/v4_ensemble_oof.py features --ensemble pre_ens3 > outputs/v4/pre_ensemble.log 2>&1 || exit 1
$PY scripts/v4_ensemble_oof.py compare-pair --ensemble pre_ens3 --against ens3 >> outputs/v4/pre_ensemble.log 2>&1 || exit 1
echo "pre queue done"
