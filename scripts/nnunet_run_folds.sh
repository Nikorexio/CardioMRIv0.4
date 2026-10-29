#!/usr/bin/env bash
# nnU-Net 2D, 5 folds x 250 epochs on our folds (JOURNAL 2026-10-11), then the 5-fold test
# ensemble.  Resumable: run the same command again.  A finished fold (checkpoint_final.pth) is
# skipped; an unfinished one continues from checkpoint_latest.pth (`--c`; nnU-Net writes it
# every 50 epochs, so an interruption costs at most ~25 min).  Stop: kill the process or Ctrl+C.
#
#   bash scripts/nnunet_run_folds.sh            # from D:\Science\CardioMRIv0.3.2
set -u
BASE="D:/Science/nnUNet_work"
export nnUNet_raw="$BASE/nnUNet_raw" nnUNet_preprocessed="$BASE/nnUNet_preprocessed"
export nnUNet_results="$BASE/nnUNet_results" nnUNet_compile=false nnUNet_n_proc_DA=4
export PYTHONIOENCODING=utf-8
TRAINER=nnUNetTrainer_250epochs
RESULTS="$nnUNet_results/Dataset501_CardioLGE/${TRAINER}__nnUNetPlans__2d"
BIN=".venv/Scripts"
LOG="$BASE/run_${TRAINER}.log"

for fold in 0 1 2 3 4; do
  dir="$RESULTS/fold_$fold"
  if [ -f "$dir/checkpoint_final.pth" ] && [ -f "$dir/validation/summary.json" ]; then
    echo "$(date '+%F %T') fold $fold: finished, skipped" | tee -a "$LOG"
    continue
  fi
  resume=""
  if [ -f "$dir/checkpoint_latest.pth" ] || [ -f "$dir/checkpoint_final.pth" ]; then
    resume="--c"
  fi
  echo "$(date '+%F %T') fold $fold: start $resume" | tee -a "$LOG"
  "$BIN/nnUNetv2_train.exe" 501 2d "$fold" -tr "$TRAINER" --npz $resume >> "$LOG" 2>&1 \
    || { echo "$(date '+%F %T') fold $fold: FAILED (see $LOG)" | tee -a "$LOG"; exit 1; }
  echo "$(date '+%F %T') fold $fold: done" | tee -a "$LOG"
done

TEST_OUT="$BASE/predictions/${TRAINER}_2d_test_ens5"
if [ "$(ls "$TEST_OUT"/*.npz 2>/dev/null | wc -l)" -lt 20 ]; then
  echo "$(date '+%F %T') test: 5-fold ensemble prediction" | tee -a "$LOG"
  "$BIN/nnUNetv2_predict.exe" -i "$nnUNet_raw/Dataset501_CardioLGE/imagesTs" -o "$TEST_OUT" \
    -d 501 -c 2d -tr "$TRAINER" -f 0 1 2 3 4 --save_probabilities >> "$LOG" 2>&1 \
    || { echo "test prediction FAILED" | tee -a "$LOG"; exit 1; }
fi
echo "$(date '+%F %T') all done" | tee -a "$LOG"
