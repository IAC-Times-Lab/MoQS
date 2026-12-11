#!/usr/bin/env bash
# Synthetic experiment on several GPUs: every mode x variant x seed is one job of run_benchmark.sh.
#   GPUS="0 1" JOBS_PER_GPU=6 bash scripts/run_synthetic_parallel.sh runs/synthetic
# Output: <out>/data/ (generated series and true quantiles), <out>/synthetic_<mode>/H96/<variant>/seed_<s>/,
#         <out>/synthetic_scores.csv (Q-MAE against the true quantiles, NMI and purity of the routing).
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -eq 1 ]] || { echo "usage: GPUS=\"0 1\" JOBS_PER_GPU=6 bash scripts/run_synthetic_parallel.sh <output dir>" >&2; exit 2; }
OUT=$1
if [[ -e "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]] && [[ "${RESUME:-0}" != 1 ]]; then
  echo "output directory is not empty: $OUT (use another directory or RESUME=1)" >&2; exit 2
fi
PYTHON=${PYTHON:-python}
MODES=${MODES:-"homogeneous variable state mixed"}
mkdir -p "$OUT/data"
csvs=()
for mode in $MODES; do
  csv="$OUT/data/synthetic_$mode.csv"
  [[ -f "$csv" ]] || "$PYTHON" -m moqs.data.synthetic_data --mode "$mode" --rows "${ROWS:-17520}" --seed "${DATA_SEED:-0}" --out "$csv"
  csvs+=("$csv")
done
export GROUP=${GROUP:-synthetic} SPLIT=ratio TARGETS=${TARGETS:-"y0,y1,y2,y3,y4,y5"} HORIZONS=${HORIZONS:-96}
export SEEDS=${SEEDS:-"42 2021 2022 2023 2024"}
RESUME=1 DATASETS="${csvs[*]}" bash scripts/run_benchmark.sh "$OUT"
[[ "${DRY_RUN:-0}" == 1 ]] && exit 0
roots=()
for mode in $MODES; do roots+=("$OUT/synthetic_$mode"); done
"$PYTHON" scripts/score_synthetic.py "${roots[@]}" --ref dec_task --csv "$OUT/synthetic_scores.csv" --device "${SCORE_DEVICE:-auto}"
echo "done: $OUT/synthetic_scores.csv"
