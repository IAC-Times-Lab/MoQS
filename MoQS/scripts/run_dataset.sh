#!/usr/bin/env bash
# One dataset in a single process (sequential). For several datasets or GPUs use run_benchmark.sh.
#   GROUP=main bash scripts/run_dataset.sh ETTh1 runs/etth1
#   VARIANTS="dec_task base_k2vae" SEEDS="42 2021" HORIZONS=96 bash scripts/run_dataset.sh weather runs/weather
# RESUME=1 continues in an existing output directory; finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh
source scripts/groups.sh
[[ $# -eq 2 ]] || { echo "usage: GROUP=main bash scripts/run_dataset.sh <dataset name or CSV> <output dir>" >&2; exit 2; }
DATASET=$1
OUT=$2
if [[ -e "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]] && [[ "${RESUME:-0}" != 1 ]]; then
  echo "output directory is not empty: $OUT (use another directory or RESUME=1)" >&2; exit 2
fi
VARIANTS=${VARIANTS:-$(group_variants "${GROUP:-main}")}
SEEDS=${SEEDS:-"42 2021 2022 2023 2024"}
for v in $VARIANTS; do variant_args "$v" > /dev/null; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
mkdir -p "$OUT"
for h in $(horizons_of "$DATASET"); do
  for s in $SEEDS; do
    for v in $VARIANTS; do run_job "$DATASET" "$h" "$v" "$s" "$OUT" || true; done
  done
done
