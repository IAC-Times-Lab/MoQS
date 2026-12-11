#!/usr/bin/env bash
# Many datasets x horizons x variants x seeds on several GPUs, several processes per GPU.
#   GPUS="0 1 3" JOBS_PER_GPU=6 DATASETS="ETTh1 ETTh2 weather" GROUP=main bash scripts/run_benchmark.sh runs/main
# Every training run is one job; jobs are assigned to the GPUS x JOBS_PER_GPU slots by estimated cost (largest
# first, to the least loaded slot), and every slot runs its jobs one after another.  The model is small, so one
# process uses only part of a GPU; several processes per GPU raise the throughput without changing any result.
# Output: <out>/<dataset>/H<h>/<variant>/seed_<s>/; the plan in <out>/plan/; logs in <out>/logs/.
# RESUME=1 continues an interrupted benchmark (finished runs are skipped).  DRY_RUN=1 prints the plan only.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib.sh
source scripts/groups.sh
[[ $# -eq 1 ]] || { echo "usage: GPUS=\"0 1\" JOBS_PER_GPU=4 DATASETS=\"ETTh1 ...\" GROUP=main bash scripts/run_benchmark.sh <output dir>" >&2; exit 2; }
OUT=$1
if [[ -e "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]] && [[ "${RESUME:-0}" != 1 ]]; then
  echo "output directory is not empty: $OUT (use another directory or RESUME=1)" >&2; exit 2
fi
GPUS=${GPUS:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-4}
DATASETS=${DATASETS:-"ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic exchange illness solar"}
VARIANTS=${VARIANTS:-$(group_variants "${GROUP:-main}")}
SEEDS=${SEEDS:-"42 2021 2022 2023 2024"}
PYTHON=${PYTHON:-python}
for v in $VARIANTS; do variant_args "$v" > /dev/null; done
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
mkdir -p "$OUT/plan" "$OUT/logs"
: > "$OUT/plan/jobs.txt"
for d in $DATASETS; do
  for h in $(horizons_of "$d"); do
    for v in $VARIANTS; do
      for s in $SEEDS; do echo "$d $h $v $s" >> "$OUT/plan/jobs.txt"; done
    done
  done
done
"$PYTHON" - "$OUT/plan" "$GPUS" "$JOBS_PER_GPU" <<'PY'
import sys
from pathlib import Path
plan, gpus, per = Path(sys.argv[1]), sys.argv[2].split(), int(sys.argv[3])
data_cost = {'traffic': 40, 'electricity': 15, 'solar': 8, 'weather': 4, 'ETTm1': 3, 'ETTm2': 3, 'ETTh1': 1, 'ETTh2': 1, 'exchange': 1, 'illness': .2,
             'traffic_S': 8, 'electricity_S': 4, 'solar_S': 2, 'exchange_S': .3, 'ETTm1_S': 1, 'ETTm2_S': 1, 'ETTh1_S': .3, 'ETTh2_S': .3}
model_cost = {'base_mmpd': 3, 'base_diffpts': 4, 'base_ppm': 2, 'base_time_moe_qh': 5, 'base_any_quantile': .5}
jobs = [line.split() for line in (plan / 'jobs.txt').read_text().splitlines() if line.strip()]
cost = lambda j: data_cost.get(j[0], 1) * max(int(j[1]), 24) / 96 * model_cost.get(j[2], 1)
slots = [(g, k) for g in gpus for k in range(per)]
load = {s: 0. for s in slots}
assign = {s: [] for s in slots}
for j in sorted(jobs, key=cost, reverse=True):
    s = min(load, key=load.get)
    assign[s].append(j)
    load[s] += cost(j)
for (g, k), js in assign.items():
    (plan / f'slot_{g}_{k}.txt').write_text(''.join(' '.join(j) + '\n' for j in js))
print(f'{len(jobs)} jobs on {len(slots)} slots ({len(gpus)} GPUs x {per} processes); '
      f'estimated load of the heaviest slot {max(load.values()):.1f}, lightest {min(load.values()):.1f}')
PY
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "DRY_RUN: plan written to $OUT/plan/"; exit 0; fi
for slot in "$OUT"/plan/slot_*.txt; do
  name=$(basename "$slot" .txt)
  gpu=$(echo "$name" | cut -d_ -f2)
  (
    while read -r d h v s; do
      [[ -z "$d" ]] && continue
      CUDA_VISIBLE_DEVICES=$gpu run_job "$d" "$h" "$v" "$s" "$OUT/$(basename "$d" .csv)" || true
    done < "$slot"
  ) > "$OUT/logs/$name.log" 2>&1 &
done
echo "started; finished runs: find $OUT -name metrics.json | wc -l"
wait
echo "all jobs finished: $OUT"
