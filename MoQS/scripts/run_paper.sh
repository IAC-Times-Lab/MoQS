#!/usr/bin/env bash
# All experiments of the paper in three stages; every experiment runs on its own GPUs.
#   STAGE=1  main_long   MoQS and 14 baselines, 10 long-term datasets x 4 horizons, SEEDS_SCREEN
#            plugin      6 backbones x {shared quantile head, parameter-matched single expert, quantile-shape experts}
#            synthetic   4 synthetic modes x 5 settings
#   STAGE=2  ablation    head and supervision ablation, ETTh1 weather electricity solar, H = 96 and 720
#            encoder     encoder ablation, same datasets and horizons
#            main_short  MoQS and 14 baselines, 8 short-term settings
#   STAGE=3  complete    the main comparisons extended to five seeds (SEEDS_EXTRA)
#            sweep       K in {4, 8, 16, 32} x A in {1, 2, 4}, ETTh1 weather electricity, H = 96
#            eff         parameters, training time, inference time and memory, electricity and traffic, H = 96
# Usage (GPU ids of the machine; an empty list skips that experiment):
#   STAGE=1 GPUS_MAIN="0 1 2" GPUS_PLUGIN="3" GPUS_SYN="3" JOBS_PER_GPU=6 bash scripts/run_paper.sh runs/paper
#   STAGE=2 GPUS_ABL="0" GPUS_ENC="1" GPUS_SHORT="2 3" bash scripts/run_paper.sh runs/paper
#   STAGE=3 GPUS_MAIN="0 1" GPUS_SWEEP="2" GPU_EFF="3" bash scripts/run_paper.sh runs/paper
# RESUME=1 continues interrupted experiments; DRY_RUN=1 only writes the job plans.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -eq 1 ]] || { echo "usage: STAGE=1 GPUS_MAIN=\"0 1\" GPUS_PLUGIN=\"2\" GPUS_SYN=\"3\" bash scripts/run_paper.sh <output dir>" >&2; exit 2; }
OUT=$1
STAGE=${STAGE:-1}
PYTHON=${PYTHON:-python}
JOBS_PER_GPU=${JOBS_PER_GPU:-6}
SEEDS_SCREEN=${SEEDS_SCREEN:-"42 2021 2022"}
SEEDS_FULL=${SEEDS_FULL:-"42 2021 2022 2023 2024"}
SEEDS_EXTRA=${SEEDS_EXTRA:-"2023 2024"}
LONG=${LONG_DATASETS:-"ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic exchange illness solar"}
SHORT=${SHORT_DATASETS:-"ETTh1_S ETTh2_S ETTm1_S ETTm2_S electricity_S solar_S traffic_S exchange_S"}
REP=${REP_DATASETS:-"ETTh1 weather electricity solar"}
mkdir -p "$OUT"
pids=()
launch() {
  local name=$1 gpus=$2; shift 2
  [[ -z "$gpus" ]] && { echo "skip $name (no GPU assigned)"; return 0; }
  echo "start $name on GPUs $gpus, log: $OUT/$name.log"
  ( export GPUS="$gpus" JOBS_PER_GPU; "$@" ) > "$OUT/$name.log" 2>&1 &
  pids+=($!)
}
case "$STAGE" in
  1)
    launch main_long "${GPUS_MAIN-}" env DATASETS="$LONG" SEEDS="$SEEDS_SCREEN" GROUP=main \
      bash scripts/run_benchmark.sh "$OUT/main_long"
    launch plugin "${GPUS_PLUGIN-}" env DATASETS="$REP" SEEDS="$SEEDS_FULL" GROUP=plugin \
      bash scripts/run_benchmark.sh "$OUT/plugin"
    launch synthetic "${GPUS_SYN-}" env SEEDS="$SEEDS_FULL" bash scripts/run_synthetic_parallel.sh "$OUT/synthetic"
    ;;
  2)
    launch ablation "${GPUS_ABL-}" env DATASETS="$REP" HORIZONS="96 720" SEEDS="$SEEDS_FULL" GROUP=ablation \
      bash scripts/run_benchmark.sh "$OUT/ablation"
    launch encoder "${GPUS_ENC-}" env DATASETS="$REP" HORIZONS="96 720" SEEDS="$SEEDS_FULL" GROUP=encoder \
      bash scripts/run_benchmark.sh "$OUT/encoder"
    launch main_short "${GPUS_SHORT-}" env DATASETS="$SHORT" SEEDS="$SEEDS_SCREEN" GROUP=main \
      bash scripts/run_benchmark.sh "$OUT/main_short"
    ;;
  3)
    launch complete "${GPUS_MAIN-}" bash -c "RESUME=1 DATASETS='$LONG' SEEDS='$SEEDS_EXTRA' GROUP=main bash scripts/run_benchmark.sh '$OUT/main_long' && \
      RESUME=1 DATASETS='$SHORT' SEEDS='$SEEDS_EXTRA' GROUP=main bash scripts/run_benchmark.sh '$OUT/main_short'"
    launch sweep "${GPUS_SWEEP-}" env DATASETS="${SWEEP_DATASETS:-ETTh1 weather electricity}" FIRST_HORIZON=1 SEEDS="$SEEDS_FULL" GROUP=sweep \
      bash scripts/run_benchmark.sh "$OUT/sweep"
    if [[ -n "${GPU_EFF:-}" ]]; then
      echo "start eff on GPU $GPU_EFF, log: $OUT/eff.log"
      ( CUDA_VISIBLE_DEVICES=$GPU_EFF "$PYTHON" scripts/measure_efficiency.py --datasets electricity traffic --horizons 96 \
          --variants dec_task --baselines $(source scripts/groups.sh; group_variants baselines) \
          --out "$OUT/efficiency.csv" ) > "$OUT/eff.log" 2>&1 &
      pids+=($!)
    fi
    ;;
  *) echo "STAGE must be 1, 2 or 3" >&2; exit 2 ;;
esac
[[ ${#pids[@]} -eq 0 ]] && { echo "no GPU was assigned in this stage" >&2; exit 2; }
echo "progress: find $OUT -name metrics.json | wc -l"
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "stage $STAGE finished (status $status)"
exit $status
