#!/usr/bin/env bash
# Stage 11h (JOURNAL 2026-10-26): controlled per-patient scar-contour offset in training / validation labels,
# sd 0.73 and 1.46 mm x {standard loss, --edl}; seed 2026; MyoSegNet reused from cv_nocmr_s2026. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
for cfg in "ls1:0.73:" "ls2:1.46:" "ls1edl:0.73:--edl" "ls2edl:1.46:--edl"; do
  IFS=: read name sd flag <<< "$cfg"
  $PY scripts/v4_cv.py --train-seed 2026 --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s2026 \
    --label-shift-sd $sd $flag --out outputs/v4/cv_${name}_s2026 >> outputs/v4/cv_${name}_s2026.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_${name}_s2026/STOP ] && exit 0
done
echo "ls queue done"
