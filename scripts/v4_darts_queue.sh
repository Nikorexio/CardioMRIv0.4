#!/usr/bin/env bash
# Stage 5b queue (pre-registered, JOURNAL 2026-10-17): search (15) -> stability -> retrain DARTS and
# random genotypes per fold/seed -> features -> filter -> comparison.  Resumable: re-run the same script.
# Needs outputs/v4/coupling_decision.json (stage 5a) with {"coupling": ..., "reference": "<run name>"}.
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe -I -W ignore::UserWarning"
export PYTHONIOENCODING=utf-8
COUPLING=$($PY -c "import json;print(json.load(open('outputs/v4/coupling_decision.json'))['coupling'])") || exit 1
REF=$($PY -c "import json;print(json.load(open('outputs/v4/coupling_decision.json'))['reference'])") || exit 1
$PY scripts/v4_darts.py search >> outputs/v4/darts_search.log 2>&1 || exit 1
[ -f outputs/v4/darts/STOP ] && exit 0
$PY scripts/v4_darts.py stability > outputs/v4/darts_stability.log 2>&1 || exit 1
for kind in darts random; do
  for s in 2026 2027 2028; do
    $PY scripts/v4_cv.py --train-seed $s --train-pool EMIDEC,MyoPS --reuse-from outputs/v4/cv_nocmr_s$s \
      --coupling $COUPLING --scar-genotype $kind --out outputs/v4/cv_${kind}_s$s \
      >> outputs/v4/cv_${kind}_s$s.console.log 2>&1 || exit 1
    [ -f outputs/v4/cv_${kind}_s$s/STOP ] && exit 0
    [ -f outputs/v4/scar_filter/${kind}_s$s/components_oof.csv ] || \
      $PY scripts/v4_scar_filter.py features --cv outputs/v4/cv_${kind}_s$s --out outputs/v4/scar_filter/${kind}_s$s \
        >> outputs/v4/scar_filter_features.log 2>&1 || exit 1
  done
  $PY scripts/v4_scar_filter.py evaluate-nocmr --variant $kind > outputs/v4/scar_filter_${kind}.log 2>&1 || exit 1
done
$PY scripts/v4_compare_variants.py --reference $REF --variants darts,random \
  --out outputs/v4/compare_darts/summary.json > outputs/v4/compare_darts.log 2>&1 || exit 1
$PY scripts/v4_compare_variants.py --reference random --variants darts \
  --out outputs/v4/compare_darts/darts_vs_random.json >> outputs/v4/compare_darts.log 2>&1 || exit 1
echo "darts queue done"
