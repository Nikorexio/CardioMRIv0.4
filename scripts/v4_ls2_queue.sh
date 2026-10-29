#!/usr/bin/env bash
# Stage 11h-2 block A (JOURNAL 2026-10-26): contour-shift label noise, sd 1.46 / 2.9 mm x {std, edl} x seeds. Resumable.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
run() {  # name seed sd flag
  $PY scripts/v4_cv.py --train-seed $2 --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$2 \
    --label-shift-sd $3 $4 --out outputs/v4/cv_$1_s$2 >> outputs/v4/cv_$1_s$2.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_$1_s$2/STOP ] && exit 0
}
run ls4 2026 2.9 ""; run ls4edl 2026 2.9 --edl
for s in 2027 2028; do
  run ls2 $s 1.46 ""; run ls2edl $s 1.46 --edl; run ls4 $s 2.9 ""; run ls4edl $s 2.9 --edl
done
echo "ls2 queue done"
