#!/usr/bin/env bash
# Stage 3: v4_base, three training seeds in sequence (resumable: re-run the same script).
cd "$(dirname "$0")/.."
for s in 2026 2027 2028; do
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -I -W ignore::UserWarning scripts/v4_cv.py \
    --train-seed $s --out outputs/v4/cv_base_s$s >> outputs/v4/cv_base_s$s.console.log 2>&1 || exit 1
  [ -f outputs/v4/cv_base_s$s/STOP ] && exit 0
done
echo "queue done"
