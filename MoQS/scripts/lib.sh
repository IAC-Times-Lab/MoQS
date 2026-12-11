#!/usr/bin/env bash
# Shared functions of the experiment scripts (sourced, not run):
#   apply_preset <dataset name | csv>   sets DATA and the preset values P_SPLIT P_CONTEXT P_HORIZONS P_EVAL P_CHUNK
#   variant_args <variant>              prints the run.py arguments of a MoQS variant or a baseline (base_<name>)
#   run_job <dataset> <horizon> <variant> <seed> <out root>
#                                       one training run -> <out root>/H<h>/<variant>/seed_<s>/; skipped when that
#                                       run already has metrics.json (so an interrupted benchmark can be resumed)
# Every setting below can be overridden from the environment.

apply_preset() {
  DATA_ROOT=${DATA_ROOT:-dataset}
  P_SPLIT=""; P_CONTEXT=""; P_HORIZONS=""; P_EVAL=""; P_CHUNK=""
  local key=$1
  if [[ -f "$1" ]]; then
    DATA=$1
    key=$(basename "$1" .csv)
  else
    case "$1" in
      ETTh1|ETTh2|ETTm1|ETTm2) DATA="$DATA_ROOT/ETT-small/$1.csv" ;;
      weather)     DATA="$DATA_ROOT/weather/weather.csv" ;;
      electricity) DATA="$DATA_ROOT/electricity/electricity.csv" ;;
      traffic)     DATA="$DATA_ROOT/traffic/traffic.csv" ;;
      exchange)    DATA="$DATA_ROOT/exchange_rate/exchange_rate.csv" ;;
      illness)     DATA="$DATA_ROOT/illness/national_illness.csv" ;;
      solar)       DATA="$DATA_ROOT/solar/solar.csv" ;;                          # scripts/prepare_solar.py
      ETTh1_S|ETTh2_S|ETTm1_S|ETTm2_S) DATA="$DATA_ROOT/ETT-small/${1%_S}.csv" ;;   # short-term ETT: same files as long-term
      electricity_S) DATA="$DATA_ROOT/gluonts/electricity_nips.csv" ;;            # scripts/prepare_gluonts.py
      solar_S)       DATA="$DATA_ROOT/gluonts/solar_nips.csv" ;;
      traffic_S)     DATA="$DATA_ROOT/gluonts/traffic_nips.csv" ;;
      exchange_S)    DATA="$DATA_ROOT/gluonts/exchange_rate_nips.csv" ;;
      *)           DATA=$1 ;;
    esac
  fi
  case "$key" in
    ETTh1|ETTh2)          P_SPLIT=ett-hour;   P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=250;  P_CHUNK=7 ;;
    ETTm1|ETTm2)          P_SPLIT=ett-minute; P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=1000; P_CHUNK=7 ;;
    weather)              P_SPLIT=ratio; P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=1000; P_CHUNK=21 ;;
    electricity|traffic)  P_SPLIT=ratio; P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=1000; P_CHUNK=64 ;;
    exchange|exchange_rate) P_SPLIT=ratio; P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=250; P_CHUNK=8 ;;
    illness|national_illness) P_SPLIT=ratio; P_CONTEXT=36; P_HORIZONS="24 36 48 60"; P_EVAL=50; P_CHUNK=7 ;;
    solar)                P_SPLIT=ratio; P_CONTEXT=96; P_HORIZONS="96 192 336 720"; P_EVAL=1000; P_CHUNK=64 ;;
    # short-term protocol (ProbTS -S, as in K2VAE): context = horizon = 24 (30 for Exchange)
    ETTh1_S|ETTh2_S)      P_SPLIT=ett-hour;   P_CONTEXT=24; P_HORIZONS="24"; P_EVAL=250;  P_CHUNK=7 ;;
    ETTm1_S|ETTm2_S)      P_SPLIT=ett-minute; P_CONTEXT=24; P_HORIZONS="24"; P_EVAL=1000; P_CHUNK=7 ;;
    electricity_S|electricity_nips) P_SPLIT=gluonts; P_CONTEXT=24; P_HORIZONS="24"; P_EVAL=250; P_CHUNK=64 ;;
    solar_S|solar_nips)   P_SPLIT=gluonts; P_CONTEXT=24; P_HORIZONS="24"; P_EVAL=250; P_CHUNK=64 ;;
    traffic_S|traffic_nips) P_SPLIT=gluonts; P_CONTEXT=24; P_HORIZONS="24"; P_EVAL=250; P_CHUNK=64 ;;
    exchange_S|exchange_rate_nips) P_SPLIT=gluonts; P_CONTEXT=30; P_HORIZONS="30"; P_EVAL=100; P_CHUNK=8 ;;
  esac
  [[ -f "$DATA" ]] || { echo "dataset not found: $DATA (names: ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic exchange illness solar; ETTh1_S ETTh2_S ETTm1_S ETTm2_S electricity_S solar_S traffic_S exchange_S; or a CSV path; DATA_ROOT=$DATA_ROOT)" >&2; return 2; }
}

# learning rate, batch size and epochs of each baseline: the settings recommended in its official code
baseline_recipe() {
  case "$1" in
    any_quantile)    echo "0.0005 1024 15" ;;
    interpdn)        echo "0.0001 256 30" ;;
    dln_sqr)         echo "0.01 64 30" ;;
    mmpd)            echo "0.0001 32 20" ;;
    k2vae)           echo "0.001 32 50" ;;
    timeprism)       echo "0.001 64 30" ;;
    ppm)             echo "0.0001 64 30" ;;
    diffpts)         echo "0.001 32 10" ;;
    dynamic_tmoe_qh) echo "0.0012 256 60" ;;
    tfps_qh)         echo "0.0005 128 100" ;;
    duet_qh)         echo "0.0005 32 100" ;;
    time_moe_qh)     echo "0.0001 16 5" ;;
    timealign_qh)    echo "0.0005 32 30" ;;
    latenttsf_qh)    echo "0.0003 256 30" ;;
    patchtst_qh)     echo "0.0001 128 100" ;;
    itransformer_qh) echo "0.0001 32 10" ;;
    dlinear_qh)      echo "0.005 32 10" ;;
    *) echo "unknown baseline: $1" >&2; return 2 ;;
  esac
}

# MoQS variants (dec_task = MoQS):
#   seg_prompt | shared | dec_<task|token|shared>[_kN][_aN][_eN][_st][_nofss][_rec|_roll|_roll_k8|_roll_w0]
#                                                [_oracle|_oracle_soft][_div|_div_strong][_wta|_wta_strong]
#   _nofss: no future-state supervision (alignment, reference and anti-collapse terms off)
#   encoder ablation (any MoQS variant):
#   _nodf   no patch distribution tokens        _nopm  no residual mixture memory (pattern mixture)
#   _nodist both (no distribution-aware part)   _noms  no multi-scale temporal convolution
#   _chfull full channel attention instead of channel-group attention
#   training and size settings (any MoQS variant; they override DIM, BATCH_SIZE, LR):
#   _d<N>   model width N (e.g. _d64)   _b<N>  batch size N (e.g. _b32)   _lr<X>  learning rate X (e.g. _lr5e-4)
# Baselines: base_<name>, name as in baselines/registry.py (base_k2vae, base_tfps_qh, ...); baseline and plug-in
#   runs use --dim ${BASE_DIM:-32} for the shared quantile head, independent of the MoQS width DIM
# Plug-in experiment: plug_<backbone>_<head>, backbone one of the +QH adapters without the _qh suffix
#   (patchtst itransformer dlinear duet tfps dynamic_tmoe time_moe timealign latenttsf), head:
#   qh   the shared quantile head (= base_<backbone>_qh)
#   qe   the quantile-shape experts of MoQS (K = EXPERTS, A = ACTIVE, task-conditioned gate)
#   qe1  the parameter-matched single expert (K = 1, A = 1, hidden width 32 d)
#   The backbone's official lr / batch / epochs are used for all three heads.
variant_args() {
  local v=$1 args=() k=${EXPERTS:-16} a=${ACTIVE:-4}
  if [[ $v == plug_* ]]; then
    local rest=${v#plug_} head=${v##*_} bb lr bs ep
    bb=${rest%_*}
    read -r lr bs ep <<< "$(baseline_recipe "${bb}_qh")" || return 2
    case "$head" in
      qh)  args=(--plugin-head qh) ;;
      qe)  args=(--plugin-head qe --experts "$k" --active "$a" --routing task --dispatch "${DISPATCH:-dense}") ;;
      qe1) args=(--plugin-head qe --experts 1 --active 1 --expert-expansion 32 --routing task) ;;
      *) echo "unknown plug-in head: $head (qh qe qe1)" >&2; return 2 ;;
    esac
    echo "--model ${bb}_qh ${args[*]} --group-size ${GROUP_SIZE:-16} --baseline-args ${BASELINE_ARGS:-{\}} --lr $lr --batch-size $bs --epochs $ep --dim ${BASE_DIM:-32}"
    return
  fi
  if [[ $v == base_* ]]; then
    local name=${v#base_} lr bs ep
    read -r lr bs ep <<< "$(baseline_recipe "$name")" || return 2
    echo "--model $name --baseline-args ${BASELINE_ARGS:-{\}} --lr $lr --batch-size $bs --epochs $ep --dim ${BASE_DIM:-32}"
    return
  fi
  case "$v" in
    seg_prompt*) args+=(--moe-site none --segment-prompt) ;;
    shared*)     args+=(--moe-site none) ;;
    dec_task*)   args+=(--moe-site decoder --routing task) ;;
    dec_token*)  args+=(--moe-site decoder --routing token) ;;
    dec_shared*) args+=(--moe-site decoder --routing shared) ;;
    dec_uniform*) args+=(--moe-site decoder --routing uniform) ;;
    *) echo "unknown variant: $v" >&2; return 2 ;;
  esac
  local name=${v//_roll_k8/_roll}
  [[ $name =~ _k([0-9]+) ]] && k=${BASH_REMATCH[1]}
  [[ $name =~ _a([0-9]+) ]] && a=${BASH_REMATCH[1]}
  args+=(--experts "$k" --active "$a")
  [[ $name =~ _e([0-9]+) ]] && args+=(--expert-expansion "${BASH_REMATCH[1]}")
  [[ $v =~ _st(_|$) ]] && args+=(--gate-grad straight_through)
  [[ $v == *_nofss* ]] && args+=(--state-weight 0 --cosine-weight 0 --recon-weight 0 --var-weight 0 --cov-weight 0)
  [[ $v =~ _nodf(_|$) ]] && args+=(--no-distribution-features)
  [[ $v =~ _nopm(_|$) ]] && args+=(--no-pattern-mixture)
  [[ $v =~ _nodist(_|$) ]] && args+=(--no-distribution-features --no-pattern-mixture)
  [[ $v =~ _noms(_|$) ]] && args+=(--no-multi-scale)
  [[ $v =~ _chfull(_|$) ]] && args+=(--channel-mode full)
  if [[ $v == *_roll_k8* ]]; then args+=(--state-mode rollout --rollout-steps 8 --rollout-weight "${ROLLOUT_WEIGHT:-0.1}")
  elif [[ $v == *_roll_w0* ]]; then args+=(--state-mode rollout --rollout-steps 4 --rollout-weight 0)
  elif [[ $v == *_roll* ]]; then args+=(--state-mode rollout --rollout-steps 4 --rollout-weight "${ROLLOUT_WEIGHT:-0.1}")
  elif [[ $v == *_rec* ]]; then args+=(--state-mode recurrent)
  else args+=(--state-mode parallel); fi
  if [[ $v == *_oracle_soft* ]]; then args+=(--oracle-route-weight "${SOFT_ORACLE_WEIGHT:-0.03}" --oracle-route-temp "${SOFT_ORACLE_TEMP:-1.0}")
  elif [[ $v == *_oracle* ]]; then args+=(--oracle-route-weight "${ORACLE_WEIGHT:-0.1}" --oracle-route-temp "${ORACLE_TEMP:-0.5}"); fi
  if [[ $v == *_div_strong* ]]; then args+=(--diversity-weight "${STRONG_DIV_WEIGHT:-0.2}" --diversity-bandwidth "${DIV_BANDWIDTH:-0.5}")
  elif [[ $v == *_div* ]]; then args+=(--diversity-weight "${DIV_WEIGHT:-0.05}" --diversity-bandwidth "${DIV_BANDWIDTH:-0.5}"); fi
  if [[ $v == *_wta_strong* ]]; then args+=(--wta-weight "${STRONG_WTA_WEIGHT:-1.0}" --wta-epsilon "${WTA_EPSILON:-0.05}")
  elif [[ $v == *_wta* ]]; then args+=(--wta-weight "${WTA_WEIGHT:-0.3}" --wta-epsilon "${WTA_EPSILON:-0.05}"); fi
  # MoQS training recipe (all variants share it)
  args+=(--batch-size "${BATCH_SIZE:-4}" --epochs "${EPOCHS:-20}" --lr "${LR:-0.001}" --local-norm
         --patch "${PATCH:-8}" --stride "${STRIDE:-8}" --group-size "${GROUP_SIZE:-16}" --dispatch "${DISPATCH:-dense}"
         --dist-weight 0 --diffusion-weight 0 --pattern-weight 0 --kl-weight 0 --no-pattern-vae)
  # size and training suffixes come last, so they override the recipe above and DIM in run_job
  [[ $v =~ _d([0-9]+)(_|$) ]] && args+=(--dim "${BASH_REMATCH[1]}")
  [[ $v =~ _b([0-9]+)(_|$) ]] && args+=(--batch-size "${BASH_REMATCH[1]}")
  [[ $v =~ _lr([0-9.]+(e-?[0-9]+)?)(_|$) ]] && args+=(--lr "${BASH_REMATCH[1]}")
  echo "${args[*]}"
}

run_job() {
  local dataset=$1 horizon=$2 variant=$3 seed=$4 root=$5
  apply_preset "$dataset" || return 2
  local run="$root/H$horizon/$variant/seed_$seed"
  if [[ -f "$run/metrics.json" ]]; then echo "finished, skipped: $run"; return 0; fi
  rm -rf "$run"; mkdir -p "$run"
  local extra
  extra=$(variant_args "$variant") || return 2
  local -a extra_arr
  read -r -a extra_arr <<< "$extra"
  local -a target_args=()
  [[ -n "${TARGETS:-}" ]] && target_args=(--targets "$TARGETS")
  local -a cmd=("${PYTHON:-python}" -u run.py --csv "$DATA" --split "${SPLIT:-${P_SPLIT:-ratio}}"
    --context "${CONTEXT:-${P_CONTEXT:-96}}" --horizon "$horizon" --dim "${DIM:-128}" --heads "${HEADS:-4}"
    --target-chunk "${TARGET_CHUNK:-${P_CHUNK:-8}}" --patience "${PATIENCE:-8}"
    --eval-every "${EVAL_EVERY:-${P_EVAL:-250}}" --selection-scale "${SELECTION_SCALE:-normalized}"
    --quantiles main17 --selection-quantiles all --training joint --seed "$seed" --device "${DEVICE:-cuda}"
    ${target_args[@]+"${target_args[@]}"} "${extra_arr[@]}" --out "$run")
  if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "${cmd[*]}"; return 0; fi
  echo "start $(basename "$DATA") H=$horizon $variant seed=$seed"
  "${cmd[@]}" > "$run/training.log" 2>&1 || { echo "failed: $run (see $run/training.log)"; return 1; }
}

horizons_of() {   # horizons of a dataset: HORIZONS if set, else the preset (FIRST_HORIZON=1 keeps the shortest)
  apply_preset "$1" > /dev/null || return 2
  local hs=${HORIZONS:-${P_HORIZONS:-96}}
  [[ "${FIRST_HORIZON:-0}" == 1 ]] && hs=${hs%% *}
  echo "$hs"
}
