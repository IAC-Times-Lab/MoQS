#!/usr/bin/env bash
# Named variant groups (sourced). VARIANTS overrides the group.
group_variants() {
  case "$1" in
    main)      echo "dec_task base_any_quantile base_interpdn base_dln_sqr base_mmpd base_k2vae base_timeprism base_ppm base_diffpts base_dynamic_tmoe_qh base_tfps_qh base_duet_qh base_time_moe_qh base_timealign_qh base_latenttsf_qh" ;;
    baselines) echo "base_any_quantile base_interpdn base_dln_sqr base_mmpd base_k2vae base_timeprism base_ppm base_diffpts base_dynamic_tmoe_qh base_tfps_qh base_duet_qh base_time_moe_qh base_timealign_qh base_latenttsf_qh" ;;
    # head and supervision ablation: shared quantile head, segment-wise heads, single expert (K = A = 1),
    # parameter-matched single expert, gate without query vectors, task-agnostic gate, no future-state supervision
    ablation)  echo "dec_task shared seg_prompt dec_task_k1_a1 dec_task_k1_a1_e32 dec_token dec_shared dec_uniform dec_task_nofss" ;;
    encoder)   echo "dec_task dec_task_nodf dec_task_nopm dec_task_nodist dec_task_noms dec_task_chfull" ;;
    sweep)     echo "dec_task_k4_a1 dec_task_k4_a2 dec_task_k4_a4 dec_task_k8_a1 dec_task_k8_a2 dec_task_k8_a4 dec_task_k16_a1 dec_task_k16_a2 dec_task dec_task_k32_a1 dec_task_k32_a2 dec_task_k32_a4" ;;
    synthetic) echo "dec_task dec_task_k1_a1 dec_task_k1_a1_e32 shared seg_prompt" ;;
    plugin)    local b out=""; for b in ${PLUGIN_BACKBONES:-patchtst itransformer dlinear duet tfps latenttsf}; do out+="plug_${b}_qh plug_${b}_qe1 plug_${b}_qe "; done; echo "${out% }" ;;
    *) echo "unknown GROUP: $1 (main baselines ablation encoder sweep synthetic plugin)" >&2; return 2 ;;
  esac
}
