"""Train and evaluate with chronology-safe splits and explicit targets."""
import argparse,math,json,random,hashlib,platform,time,os
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from moqs.model import Config,Model
from baselines.reference import Baseline
from baselines.registry import BASELINES, build_baseline
from moqs.data.ts_data import read_csv, WORLDTS, Windows as WindowsV4, ExplicitWindows
from moqs.utils.coverage_metrics import cpaw
from moqs.utils.gpu_metrics import StreamingMetrics
from moqs.data.gpu_data import GPUWindowLoader
from moqs.utils.quantile_config import (MAIN17, LEGACY7, BENCHMARK9, STANDARD_COVERAGES,
                             central_intervals, find_indices, group_summary, parse_quantiles)

class Windows(Dataset):
    def __init__(self,a,start,end,L,H,stride=1,target_indices=None):
        self.a=a;self.L=L;self.H=H;self.targets=list(range(a.shape[1])) if target_indices is None else target_indices
        self.origins=list(range(max(L,start),end-H+1,stride))
        if not self.origins: raise ValueError(f'No valid windows in [{start},{end})')
    def __len__(self): return len(self.origins)
    def __getitem__(self,i):
        t=self.origins[i];return torch.from_numpy(self.a[t-self.L:t].copy()),torch.from_numpy(self.a[t:t+self.H,self.targets].copy())

def interval_metrics(y, q, taus):
    result={}
    for spec in central_intervals(taus):
        name,lo,hi=spec.label,spec.lower,spec.upper
        lower=q[...,spec.lower_index]; upper=q[...,spec.upper_index]; alpha=1-spec.nominal
        covered=((y>=lower)&(y<=upper)).float(); width=upper-lower
        score=width+(2/alpha)*(lower-y).clamp_min(0)+(2/alpha)*(y-upper).clamp_min(0)
        coverage=covered.mean().item()
        result[name]={'available':True,'lower_quantile':lo,'upper_quantile':hi,'nominal_coverage':spec.nominal,'picp':coverage,'coverage_error':abs(coverage-spec.nominal),'mpiw':width.mean().item(),'interval_score':score.mean().item(),
                      'per_variable':{'picp':covered.mean((0,1)).tolist(),'mpiw':width.mean((0,1)).tolist(),'interval_score':score.mean((0,1)).tolist()},
                      'per_horizon':{'picp':covered.mean((0,2)).tolist(),'mpiw':width.mean((0,2)).tolist(),'interval_score':score.mean((0,2)).tolist()}}
    for label in STANDARD_COVERAGES:
        result.setdefault(label,{'available':False,'reason':'required symmetric quantile pair is missing'})
    return result

def oracle_summary(o):
    """Gate-versus-oracle summary; constant_policy_hit_rate is the hit rate of always choosing the A experts
    that are most often best, so oracle_hit_rate is only informative when it clearly exceeds it."""
    if o is None:return None
    n=o['tokens'];best=o['best_counts'].double();best=best/best.sum();sel=o['selected_counts'].double()
    active=int(round(float(sel.sum())/n));nz=best[best>0]
    return {'oracle_hit_rate':o['hit']/n,'constant_policy_hit_rate':float(best.sort(descending=True).values[:active].sum()),
            'oracle_best_distribution':best.tolist(),'oracle_best_entropy_normalized':float(-(nz*nz.log()).sum()/math.log(len(best))) if len(best)>1 else 0.,
            'gate_selection_distribution':(sel/sel.sum()).tolist(),
            'mixture_pinball':o['mixture']/n,'best_selected_expert_pinball':o['best_selected']/n,'oracle_expert_pinball':o['best_overall']/n,
            'realised_gating_regret':(o['mixture']-o['best_overall'])/n,'scale':'window-local (normalized)',
            'note':'oracle = best single expert on the realised value of each token; hit = the oracle expert is among the A selected'}
def gate_risk_summary(o):
    """Realised counterparts of the risk bound R(Q) <= min_k R_k - Gamma + E[G] (window-local normalized scale).
    r_k is replaced by the realised loss l_k of each token, so gamma_hat and gating_error_hat both exceed their
    population values by the same amount E[min_k r_k] - E[min_k l_k] >= 0; their difference net_gain_hat =
    min_k R_k - E[sum_k w_k l_k] is unbiased for Gamma - E[G]."""
    if o is None or 'expert_loss_sum' not in o:return None
    n=o['tokens'];R=o['expert_loss_sum'].double()/n;min_r=float(R.min());oracle=o['best_overall']/n;weighted=o['weighted']/n;mix=o['mixture']/n
    return {'expert_risk':R.tolist(),'best_single_expert':int(R.argmin()),'min_expert_risk':min_r,'oracle_risk_realised':oracle,
            'gamma_hat':min_r-oracle,'gating_error_hat':weighted-oracle,'net_gain_hat':min_r-weighted,'weighted_expert_risk':weighted,
            'mixture_risk':mix,'mixture_minus_best_single':mix-min_r,'bound_holds':bool(mix<=weighted+1e-9),'jensen_violation_rate':o['jensen_violations']/n,
            'scale':'window-local (normalized)','note':'gamma_hat = min_k R_k - E[min_k l_k]; gating_error_hat = E[sum_k w_k l_k] - E[min_k l_k]; net_gain_hat = gamma_hat - gating_error_hat (unbiased for Gamma - E[G]); bound: mixture_risk <= weighted_expert_risk = min_k R_k - gamma_hat + gating_error_hat'}
def diversity_summary(o):
    """Expert shape diversity in the window-local scale (see research_layers.expert_shape_stats)."""
    if o is None:return None
    n=o['tokens'];sel=o['selected_counts'].double();p=sel/sel.sum();nz=p[p>0]
    return {'pairwise_l1_relative':o['pair_rel']/n,'selected_pairwise_l1_relative':o['selected_rel']/o['selected_tokens'] if o['selected_tokens'] else None,
            'shape_cosine':o['shape_cos']/n,'rbf_similarity_h0.5':o['rbf_similarity']/n,
            'expert_mean_shape':(o['expert_shape_sum']/n).tolist(),'expert_mean_width':(o['expert_width_sum']/n).tolist(),
            'mixture_mean_width':o['mixture_width']/n,'effective_experts':float(torch.exp(-(nz*nz.log()).sum())),
            'note':'pairwise_l1_relative: mean |Delta_i - Delta_j| over expert pairs divided by the mean expert width (0 = identical experts); shape_cosine near 1: experts differ at most by width; effective_experts = exp(entropy of the gate selection distribution)'}
def prediction_stride(n_windows,horizon,targets,levels,setting='auto',budget=2e8):
    """Save every stride-th test window: all of them unless the array would exceed `budget` floats."""
    if setting!='auto':return max(1,int(setting))
    return max(1,math.ceil(n_windows*horizon*targets*levels/budget))
def metrics(model,loader,device,mean,std,prediction_path=None,ranges=None,provenance=None,diagnostics=True,selection_only=False,save_setting='auto'):
    """Evaluation on `loader`, accumulated on the device (gpu_metrics.StreamingMetrics).
    selection_only: only the pinball losses used for checkpoint selection (fast path inside training).
    diagnostics: gate-vs-oracle and expert-diversity diagnostics (final evaluation only)."""
    model.eval();sm=StreamingMetrics(model.taus.to(device),mean.to(device),std.to(device),selection_only)
    mean_d=mean.to(device);std_d=std.to(device);sums={};count=0;oracle=None;signatures=[];saved_q=[];saved_y=[];saved_idx=[];offset=0;stride=1
    if prediction_path is not None:
        cfg=model.cfg;stride=prediction_stride(len(loader.dataset.origins),cfg.horizon,len(cfg.target_indices),len(cfg.quantiles),save_setting)
    with torch.no_grad():
        for x,y,fc in loader:
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            o=model(x,fc.to(device) if model.cfg.future_cov_dim else None);B=len(x);sm.update(o['quantiles'],y)
            if not selection_only:
                count+=B
                for key in ('load','routed_load','routed_importance','task_load'):
                    if o.get(key) is not None:sums[key]=sums.get(key,0)+o[key].detach()*B
                if diagnostics and 'router_mask' in o and hasattr(model,'oracle_diagnostics'):
                    d=model.oracle_diagnostics(x,y,o);oracle=d if oracle is None else {k:oracle[k]+d[k] for k in d}
                if prediction_path is not None:
                    idx=torch.arange(offset,offset+B,device=device);keep=idx%stride==0
                    if keep.any():
                        saved_q.append((o['quantiles'][keep]*std_d[:,None]+mean_d[:,None]).float().cpu());saved_y.append((y[keep]*std_d+mean_d).float().cpu());saved_idx.append(idx[keep].cpu())
                        if 'routing_signature' in o:signatures.append(o['routing_signature'][keep].detach().float().cpu())
            offset+=B
    if selection_only:return sm.selection()
    result=sm.finalize(ranges)
    if prediction_path is not None:
        idx=torch.cat(saved_idx).numpy();meta=dict(provenance or {});meta['prediction_stride']=stride
        values={'predictions':torch.cat(saved_q).numpy(),'targets':torch.cat(saved_y).numpy(),'quantiles':model.taus.cpu().numpy(),'origins':np.asarray(loader.dataset.origins)[idx],'metadata_json':np.asarray(json.dumps(meta))}
        if signatures:values['routing_signature']=torch.cat(signatures).numpy()
        np.savez_compressed(prediction_path,**values)
    avg={k:(v/count) for k,v in sums.items()}
    routing_diagnostics=None
    if 'routed_load' in avg:
        cfg=model.cfg;active=cfg.experts if cfg.routing in ('dense','uniform') else cfg.active
        routing_diagnostics={'total_experts':cfg.experts,'always_on_experts':cfg.always_on,'active_experts':active,
          'active_routed_experts':active-cfg.always_on,'activation_rate':(avg['load']*active).tolist(),
          'routed_selection_fraction':avg['routed_load'].tolist(),'routed_importance':avg['routed_importance'].tolist(),
          'note':'activation_rate is the fraction of token-task assignments using each expert; routed_selection_fraction sums to 1 over routable experts.'}
    result.update({'expert_fraction':avg['load'].tolist() if 'load' in avg else None,'expert_fraction_by_group_and_target':avg['task_load'].tolist() if 'task_load' in avg else None,
                   'routing_diagnostics':routing_diagnostics,'oracle_routing':oracle_summary(oracle),'gate_risk':gate_risk_summary(oracle),'expert_diversity':diversity_summary(oracle),'saved_prediction_stride':stride if prediction_path is not None else None})
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['moe','linear','patch_transformer','pattern_fusion',*BASELINES],default='moe');p.add_argument('--export-windows',default='',help='write the standardised train/val/test windows of this exact split to an .npz file and exit (for baselines run outside run.py)');p.add_argument('--baseline-args',default='{}',help='JSON dict of options for an official-code baseline, e.g. {"num_samples": 100}');p.add_argument('--csv',required=True);p.add_argument('--columns',default='');p.add_argument('--targets',default='');p.add_argument('--out',default='runs/experiment');p.add_argument('--time-column',default='date')
    p.add_argument('--context',type=int,default=96);p.add_argument('--horizon',type=int,default=24);p.add_argument('--patch',type=int,default=8);p.add_argument('--stride',type=int,default=4);p.add_argument('--dim',type=int,default=48);p.add_argument('--heads',type=int,default=4);p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--experts',type=int,default=6);p.add_argument('--active',type=int,default=2);p.add_argument('--group-size',type=int,default=8);p.add_argument('--target-chunk',type=int,default=8);p.add_argument('--quantiles',default='main17',help='main17, legacy7, benchmark9, or sorted comma-separated values including 0.5');p.add_argument('--selection-quantiles',default='all',help='validation checkpoint selection: all, common7, benchmark9, or a supported comma-separated subset')
    p.add_argument('--always-on-experts',type=int,default=0,help='always active experts inside --experts; --active counts both always-on and routed experts')
    p.add_argument('--routing',choices=['task','token','dense','shared','uniform'],default='task',help='decoder experts: uniform = equal-weight average of all K experts, no gate; task = gate on [state; task query]; token = query zeroed (the task-specific state still carries the task); shared = gate on the mean state over targets, task-agnostic; dense = all experts');p.add_argument('--router-noise-std',type=float,default=0.0,help='Gaussian noise on routing logits during training only');p.add_argument('--quantile-head',choices=['center','lower'],default='center');p.add_argument('--no-history-temporal',action='store_true');p.add_argument('--no-variable-attention',action='store_true');p.add_argument('--no-future-attention',action='store_true')
    p.add_argument('--state-weight',type=float,default=.1);p.add_argument('--recon-weight',type=float,default=.1);p.add_argument('--var-weight',type=float,default=.01);p.add_argument('--cov-weight',type=float,default=.01);p.add_argument('--balance-weight',type=float,default=.01);p.add_argument('--change-weight',type=float,default=0.)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=5);p.add_argument('--lr',type=float,default=.001);p.add_argument('--weight-decay',type=float,default=.0001);p.add_argument('--max-train-batches',type=int,default=0,help='debug only; 0 uses all training batches')
    p.add_argument('--calibration-steps',type=int,default=0,help='reserve the end of validation period for separate calibration');p.add_argument('--split',choices=['ratio','ett-hour','ett-minute','gluonts'],default='ratio',help='gluonts: short-term protocol, train range and rolling test origins from --split-file');p.add_argument('--split-file',default='',help='gluonts split: JSON written by scripts/prepare_gluonts.py (default <csv>.split.json)');p.add_argument('--val-windows',type=int,default=0,help='gluonts split: validation windows of H steps at the end of the training range (0 = as many as test windows)');p.add_argument('--train-ratio',type=float,default=.7);p.add_argument('--val-ratio',type=float,default=.1);p.add_argument('--window-stride',type=int,default=1);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='auto')
    p.add_argument('--data-format',choices=['wide','dag'],default='wide');p.add_argument('--dataset',choices=WORLDTS);p.add_argument('--protocol',choices=['short','long']);p.add_argument('--known-future',default='',help='comma-separated columns available for every forecast horizon; never include target')
    p.add_argument('--channel-mode',choices=['group','full'],default='group');p.add_argument('--channel-group-width',type=int,default=4);p.add_argument('--channel-group-stride',type=int,default=2);p.add_argument('--no-future-cross',action='store_true');p.add_argument('--reference-mode',choices=['causal','local'],default='causal');p.add_argument('--distribution-bins',type=int,default=21);p.add_argument('--diffusion-steps',type=int,default=50);p.add_argument('--diffusion-patch',type=int,default=4);p.add_argument('--dist-weight',type=float,default=.05);p.add_argument('--diffusion-weight',type=float,default=.05);p.add_argument('--no-multi-scale',action='store_true');p.add_argument('--temporal-kernels',default='3,5,9');p.add_argument('--no-target-context',action='store_true');p.add_argument('--cosine-weight',type=float,default=.05);p.add_argument('--no-pattern-mixture',action='store_true');p.add_argument('--no-pattern-vae',action='store_true',help='use only the M Gaussian-component tokens as history distribution memory');p.add_argument('--core-objective',action='store_true',help='paper main objective: quantile + state alignment + anti-collapse + load balance; disables distribution/denoising auxiliaries and the variational mixture encoding');p.add_argument('--mixture-components',type=int,default=4);p.add_argument('--mixture-em-steps',type=int,default=5);p.add_argument('--drift-window',type=int,default=9);p.add_argument('--pattern-weight',type=float,default=.01);p.add_argument('--kl-weight',type=float,default=.001);p.add_argument('--local-norm',action='store_true');p.add_argument('--local-scale-floor',type=float,default=.1);p.add_argument('--no-distribution-features',action='store_true');p.add_argument('--state-mode',choices=['parallel','recurrent','rollout'],default='parallel',help='rollout: one-shot future states drive a step-by-step latent transition from the history state (see --rollout-steps/--rollout-weight)');p.add_argument('--training',choices=['joint','freeze','pretrain_joint','pretrain_router_frozen','pretrain_freeze_joint'],default='joint');p.add_argument('--head-epochs',type=int,default=10,help='pretrain_freeze_joint: epochs of the middle stage that trains only the decoder on frozen states');p.add_argument('--pretrain-epochs',type=int,default=10);p.add_argument('--pretrain-lr',type=float,default=None);p.add_argument('--backbone-lr-factor',type=float,default=1.)
    p.add_argument('--moe-site',choices=['encoder','decoder','none'],default='encoder',help='encoder: experts correct history tokens per task ; decoder: task-conditioned quantile-shape experts (MoQS); none: no experts');p.add_argument('--segment-prompt',action='store_true',help='control without experts: TimeMosaic-style segment prompts in the future mixer plus segment-specific quantile heads');p.add_argument('--prompt-len',type=int,default=4);p.add_argument('--renorm-topk',action='store_true',help='encoder site: renormalize the top-A gate weights to sum to one (the decoder site always does)');p.add_argument('--router-z-weight',type=float,default=0.,help='weight of the router z-loss mean(logsumexp(logits)^2)')
    p.add_argument('--dispatch',choices=['dense','sparse'],default='dense',help='decoder experts: dense evaluates all K experts (reference); sparse sends each token only to its A selected experts (same output, A/K expert compute)');p.add_argument('--expert-expansion',type=int,default=2,help='decoder expert hidden width = expansion * dim');p.add_argument('--plugin-head',choices=['qh','qe'],default='qh',help='plug-in experiment, baselines with a per-step state (+QH adapters): qh = shared quantile head, qe = quantile-shape experts (uses --experts/--active/--expert-expansion/--routing/--dispatch/--group-size)');p.add_argument('--rollout-steps',type=int,default=4,help='state-mode rollout: depth k of the multi-step latent consistency loss');p.add_argument('--rollout-weight',type=float,default=.1,help='state-mode rollout: weight of the k-step latent consistency loss');p.add_argument('--oracle-route-weight',type=float,default=0.,help='decoder experts: weight of the oracle routing supervision (cross-entropy between the gate and soft targets from each expert\'s pinball loss on the realised future); 0 disables it');p.add_argument('--oracle-route-temp',type=float,default=.5,help='temperature of the oracle routing targets (on per-token standardised expert losses)')
    p.add_argument('--wta-weight',type=float,default=0.,help='decoder experts: weight of relaxed winner-takes-all expert training (each token trains mainly the expert with the lowest own pinball loss); 0 disables it');p.add_argument('--wta-epsilon',type=float,default=.05,help='relaxed WTA: total weight shared by the non-winning experts');p.add_argument('--gate-grad',choices=['standard','straight_through'],default='standard',help='decoder experts: standard = gate learns only through the renormalized top-A weights (no prediction-loss gradient when A=1); straight_through = unchanged forward, full-softmax gate gradient over all K experts (training uses the dense path)');p.add_argument('--diversity-weight',type=float,default=0.,help='decoder experts: weight of the expert diversity constraint (mean RBF similarity of the width-normalized expert shapes); 0 disables it');p.add_argument('--diversity-bandwidth',type=float,default=.5,help='bandwidth h of the diversity kernel, in units of the mean expert width');p.add_argument('--data-device',choices=['auto','cpu'],default='auto',help='auto: keep the series on the training device and cut batches there (gpu_data.GPUWindowLoader, same batches as the DataLoader); cpu: torch DataLoader');p.add_argument('--eval-batch-size',type=int,default=0,help='batch size for validation / test (0: automatic, about 2e5 target-steps per batch); predictions do not depend on it');p.add_argument('--save-predictions',default='auto',help='test predictions saved to test_predictions.npz: auto = every window unless the array exceeds 2e8 floats, then every k-th; or an integer stride');p.add_argument('--eval-every',type=int,default=0,help='also validate every N optimizer steps inside an epoch (0: only at the end of each epoch); --patience then counts evaluations');p.add_argument('--selection-scale',choices=['raw','normalized'],default='raw',help='checkpoint selection on the raw data scale or on the standardized scale of the training loss; both are always reported')
    a=p.parse_args()
    if a.core_objective:
        a.dist_weight=0.;a.diffusion_weight=0.;a.pattern_weight=0.;a.kl_weight=0.;a.no_pattern_vae=True
    if a.protocol:
        if not a.dataset:raise ValueError('--protocol requires --dataset')
        a.context,a.horizon= ((60,10) if a.protocol=='short' else (180,30)) if a.dataset in ('Colbun','Rapel') else ((168,24) if a.protocol=='short' else (720,360))
        a.split='ratio';a.train_ratio=.7;a.val_ratio=.1
    if a.model != 'moe' and a.training != 'joint':raise ValueError('baselines only support joint training')
    if a.model != 'moe' and a.always_on_experts:raise ValueError('always-on experts apply only to --model moe')
    if a.model != 'moe' and (a.moe_site!='encoder' or a.segment_prompt):raise ValueError('--moe-site and --segment-prompt apply only to --model moe')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    if a.epochs<1 or a.window_stride<1 or a.patience<1 or a.max_train_batches<0:raise ValueError('Invalid training arguments')
    df=read_csv(a.csv,a.data_format,a.time_column);n=len(df);timestamps=None
    if a.time_column in df:
        ts=pd.to_datetime(df[a.time_column],errors='raise');
        if not ts.is_monotonic_increasing or ts.duplicated().any():raise ValueError('timestamp must be strictly increasing')
        timestamps=ts.astype(str).to_numpy()
    cols=[x.strip() for x in a.columns.split(',') if x.strip()] if a.columns else [x for x in df.select_dtypes(include='number').columns if x!=a.time_column]
    targets=[x.strip() for x in a.targets.split(',') if x.strip()] if a.targets else ([cols[-1]] if a.dataset else cols.copy())
    future_cols=[x.strip() for x in a.known_future.split(',') if x.strip()]
    if len(set(future_cols))!=len(future_cols) or any(x not in cols or x in targets for x in future_cols):raise ValueError('known-future columns must be unique input columns and cannot include targets')
    future_ids=[cols.index(x) for x in future_cols]
    if not cols or len(set(cols))!=len(cols) or any(x not in cols for x in targets):raise ValueError('targets must be nonempty and included in unique input columns')
    ids=[cols.index(x) for x in targets];raw=df[cols].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():raise ValueError('NaN or Inf in input columns')
    explicit=None
    if a.split=='gluonts':
        # short-term protocol (ProbTS / GluonTS *_nips): the model is trained on the GluonTS training range and
        # tested at the rolling test origins of the dataset; validation = the last val_windows windows of H steps
        # of the training range, training windows end before the first of them
        split_path=Path(a.split_file or a.csv+'.split.json')
        if not split_path.exists():raise FileNotFoundError(f'gluonts split file not found: {split_path} (scripts/prepare_gluonts.py writes it)')
        sp=json.loads(split_path.read_text());gl_train=int(sp['train_end']);test_origins=[int(t) for t in sp['test_origins']]
        if sp.get('prediction_length') and int(sp['prediction_length'])!=a.horizon:raise ValueError(f"gluonts split was made for horizon {sp['prediction_length']}, got --horizon {a.horizon}")
        if a.calibration_steps:raise ValueError('--calibration-steps is not supported with --split gluonts')
        k=a.val_windows or len(test_origins);val_origins=[gl_train-a.horizon*(k-i) for i in range(k)]
        train_end=val_origins[0];val_end=gl_train;test_end=n
        if train_end-a.context-a.horizon<1:raise ValueError(f'gluonts split leaves no training windows (training range {gl_train}, {k} validation windows)')
        if min(test_origins)<gl_train:raise ValueError('gluonts test origins must not lie inside the training range')
        explicit=(val_origins,test_origins)
    elif a.split.startswith('ett-'):
        unit=24*(4 if a.split=='ett-minute' else 1);train_end=12*30*unit;val_end=16*30*unit;test_end=20*30*unit
        if n<test_end:raise ValueError(f'ETT standard requires {test_end} rows, found {n}')
    else:
        if not 0<a.train_ratio<1 or not 0<a.val_ratio<1 or a.train_ratio+a.val_ratio>=1:raise ValueError('invalid split ratios')
        train_end=int(n*a.train_ratio);val_end=int(n*(a.train_ratio+a.val_ratio));test_end=n
    if a.calibration_steps<0:raise ValueError('calibration-steps must be nonnegative')
    validation_end=val_end-a.calibration_steps
    if a.calibration_steps and (a.calibration_steps<a.horizon or validation_end-train_end<a.horizon):
        raise ValueError('both validation and calibration segments must be at least one horizon long')
    mean=raw[:train_end].mean(0);std=raw[:train_end].std(0);std=np.where(std<1e-6,1.,std);data=(raw-mean)/std
    levels=parse_quantiles(a.quantiles)
    selection=(levels if a.selection_quantiles=='all' else LEGACY7 if a.selection_quantiles=='common7' else parse_quantiles(a.selection_quantiles,require_median=False))
    selection_indices,selection_missing=find_indices(levels,selection)
    if selection_missing:raise ValueError(f'selection quantiles are not model outputs: {selection_missing}')
    cfg=Config(channels=len(cols),context=a.context,horizon=a.horizon,patch=a.patch,stride=a.stride,dim=a.dim,heads=a.heads,dropout=a.dropout,experts=a.experts,active=a.active,always_on=a.always_on_experts,group_size=a.group_size,target_chunk=a.target_chunk,target_indices=tuple(ids),quantiles=levels,history_temporal=not a.no_history_temporal,variable_attention=not a.no_variable_attention,future_attention=not a.no_future_attention,routing=a.routing,router_noise_std=a.router_noise_std,quantile_head=a.quantile_head,state_mode=a.state_mode,future_cov_dim=len(future_ids),distribution_features=not a.no_distribution_features,local_norm=a.local_norm,local_scale_floor=a.local_scale_floor,pattern_mixture=not a.no_pattern_mixture,pattern_vae=not a.no_pattern_vae,mixture_components=a.mixture_components,mixture_em_steps=a.mixture_em_steps,drift_window=a.drift_window,multi_scale=not a.no_multi_scale,temporal_kernels=tuple(map(int,a.temporal_kernels.split(','))),target_context=not a.no_target_context,channel_mode=a.channel_mode,channel_group_width=a.channel_group_width,channel_group_stride=a.channel_group_stride,future_cross=not a.no_future_cross,reference_mode=a.reference_mode,distribution_bins=a.distribution_bins,diffusion_steps=a.diffusion_steps,diffusion_patch=a.diffusion_patch,moe_site=a.moe_site,renorm_topk=a.renorm_topk,segment_prompt=a.segment_prompt,prompt_len=a.prompt_len,dispatch=a.dispatch,expert_expansion=a.expert_expansion,plugin_head=a.plugin_head,rollout_steps=a.rollout_steps,gate_grad=a.gate_grad)
    if cfg.moe_site=='decoder' and cfg.routing not in ('dense','uniform') and cfg.experts>1 and cfg.active-cfg.always_on==1 and cfg.gate_grad=='standard':print('warning: with one routed expert per token the renormalized gate weight is constant, so the gate gets no gradient from the prediction loss; use --gate-grad straight_through',flush=True)
    if explicit is None:
        sets=[WindowsV4(data,s,e,cfg.context,cfg.horizon,a.window_stride,ids,future_ids) for s,e in [(0,train_end),(train_end,validation_end),(val_end,test_end)]]
    else:
        sets=[WindowsV4(data,0,train_end,cfg.context,cfg.horizon,a.window_stride,ids,future_ids),
              ExplicitWindows(data,explicit[0],cfg.context,cfg.horizon,ids,future_ids),ExplicitWindows(data,explicit[1],cfg.context,cfg.horizon,ids,future_ids)]
    if a.export_windows:
        def stack(ds):
            xs,ys=zip(*[ds[i][:2] for i in range(len(ds))]);return torch.stack(xs).numpy(),torch.stack(ys).numpy()
        out={}
        for role,ds in zip(('train','val','test'),sets):
            out[f'x_{role}'],out[f'y_{role}']=stack(ds);out[f'origins_{role}']=np.asarray(ds.origins)
        np.savez_compressed(a.export_windows,**out,target_mean=mean[ids],target_std=std[ids],quantiles=np.asarray(levels),
                            metadata_json=np.asarray(json.dumps({'csv':a.csv,'columns':cols,'targets':targets,'split':[train_end,validation_end,val_end,test_end],'context':cfg.context,'horizon':cfg.horizon,'note':'x and y are standardised with training-set mean/std; multiply by target_std and add target_mean to recover y'})))
        print('exported windows to',a.export_windows);return
    shuffle_generator=torch.Generator().manual_seed(a.seed)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    eval_bs=a.eval_batch_size or max(a.batch_size,min(256,int(2e5/(cfg.horizon*len(ids)))))
    cal_set=WindowsV4(data,validation_end,val_end,cfg.context,cfg.horizon,a.window_stride,ids,future_ids) if a.calibration_steps else None
    if a.model=='moe' and a.data_device=='auto':
        data_device=torch.from_numpy(data).to(device)
        loaders=[GPUWindowLoader(ds,data_device,a.batch_size if i==0 else eval_bs,shuffle=(i==0),generator=(shuffle_generator if i==0 else None)) for i,ds in enumerate(sets)]
        cal_loader=GPUWindowLoader(cal_set,data_device,eval_bs) if cal_set is not None else None
    else:
        loaders=[DataLoader(ds,batch_size=a.batch_size if i==0 else eval_bs,shuffle=(i==0),generator=(shuffle_generator if i==0 else None)) for i,ds in enumerate(sets)]
        cal_loader=DataLoader(cal_set,batch_size=eval_bs,shuffle=False) if cal_set is not None else None
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device);model=(Model(cfg) if a.model=='moe' else Baseline(cfg,a.model) if a.model in ('linear','patch_transformer','pattern_fusion') else build_baseline(a.model,cfg,json.loads(a.baseline_args))).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    if a.plugin_head=='qe' and not any(type(m).__name__=='QuantileHead' for m in model.modules()):raise ValueError('--plugin-head qe needs a baseline with a per-step state head (a +QH adapter, e.g. patchtst_qh, duet_qh)')
    path=Path(a.out);path.mkdir(parents=True,exist_ok=True)
    if any((path/f).exists() for f in ('manifest.json','history.json','best.pt','metrics.json')):raise FileExistsError(f'Output directory already contains an experiment: {path}; choose a new --out')
    best=float('inf');stale=0;tmean=torch.from_numpy(mean[ids]);tstd=torch.from_numpy(std[ids]);history=[];ranges=(raw[:train_end,ids].max(0)-raw[:train_end,ids].min(0)).tolist()
    digest=hashlib.sha256(Path(a.csv).read_bytes()).hexdigest();manifest={'sha256':digest,'rows':n,'split':[train_end,val_end,test_end],'validation_end':validation_end,'calibration_steps':a.calibration_steps,'timestamps':[str(timestamps[i]) for i in [0,train_end-1,train_end,val_end-1,val_end,test_end-1]] if timestamps is not None else None,'inputs':cols,'targets':targets,'known_future_columns':future_cols,'config':asdict(cfg),'args':vars(a),'torch':torch.__version__,'python':platform.python_version(),'device':str(device),'parameter_count':sum(p.numel() for p in model.parameters()),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}
    (path/'manifest.json').write_text(json.dumps(manifest,indent=2));start=time.time()
    def run_stage(stage,epochs,objective,init_best=float('inf')):
        nonlocal optimizer,history
        if epochs<1: raise ValueError('each requested stage needs at least one epoch')
        for name,param in model.named_parameters():
            param.requires_grad = (name.startswith('head.') if objective=='head' else not name.startswith('head.') if objective=='state' else not name.startswith('gate.') if objective=='gate_frozen' else True)
            if any(name.startswith(prefix) for prefix in getattr(model,'frozen_prefixes',())):param.requires_grad=False
        backbone=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
        head=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('head.')]
        lr=a.pretrain_lr if objective=='state' and a.pretrain_lr is not None else a.lr
        groups=[]
        if backbone:groups.append({'params':backbone,'lr':lr*(a.backbone_lr_factor if objective in ('joint','gate_frozen') and stage.startswith('finetune') else 1.)})
        if head:groups.append({'params':head,'lr':lr})
        optimizer=torch.optim.AdamW(groups,weight_decay=a.weight_decay)
        # init_best carries the best validation score of an earlier decoder stage, so a later stage only overwrites best.pt when it improves on it
        best=init_best;stale=0;step=0;stop=False;stage_path=path/('stage1.pt' if objective=='state' else 'best.pt')
        def set_train_mode():
            model.train()
            if objective=='head':model.eval();model.head.train()
        bad=torch.zeros((),dtype=torch.bool,device=device)
        def evaluate(epoch,sums,n_batches,partial):
            # one validation pass; with --eval-every it also runs inside an epoch, and --patience then counts evaluations
            nonlocal best,stale
            if bool(bad):raise RuntimeError('Non-finite loss')
            model.eval();extra={}
            if objective=='state':
                total=0.;count=0
                with torch.no_grad():
                    for x,y,fc in loaders[1]:
                        x=x.to(device);y=y.to(device);fc=fc.to(device) if cfg.future_cov_dim else None
                        ls=model.losses(x,y,model(x,fc),state_weight=a.state_weight,recon_weight=a.recon_weight,var_weight=a.var_weight,cov_weight=a.cov_weight,balance_weight=a.balance_weight,change_weight=a.change_weight,pattern_weight=a.pattern_weight,kl_weight=a.kl_weight,cosine_weight=a.cosine_weight,dist_weight=a.dist_weight,diffusion_weight=a.diffusion_weight,aux_enabled=(objective in ('joint','gate_frozen')),router_z_weight=a.router_z_weight,rollout_weight=a.rollout_weight,oracle_route_weight=a.oracle_route_weight,oracle_route_temp=a.oracle_route_temp,diversity_weight=a.diversity_weight,diversity_bandwidth=a.diversity_bandwidth,wta_weight=a.wta_weight,wta_epsilon=a.wta_epsilon)
                        total+=float(ls['total']-ls['pinball'])*len(x);count+=len(x)
                val_score=total/count;criterion='state_objective'
            else:
                current=metrics(model,loaders[1],device,tmean,tstd,selection_only=True)
                each=current['pinball_each_normalized'] if a.selection_scale=='normalized' else current['pinball_each']
                val_score=sum(each[i] for i in selection_indices)/len(selection_indices)
                criterion=a.selection_scale+'_pinball'+('' if a.selection_quantiles=='all' else '_selected')
                extra={'val_raw_pinball':current['mean_pinball'],'val_normalized_pinball':current['mean_pinball_normalized']}
            row={'stage':stage,'epoch':epoch+1,'step':step,'partial_epoch':partial,'train_losses':{k:float(v)/max(1,n_batches) for k,v in sums.items()},'validation_criterion':criterion,'val_score':val_score,**extra,'seconds':time.time()-start};history.append(row);print(json.dumps(row),flush=True)
            (path/'history.json').write_text(json.dumps(history,indent=2))
            if val_score<best:
                best=val_score;stale=0;torch.save({'model':model.state_dict(),'model_kind':a.model,'config':asdict(cfg),'mean':mean.tolist(),'std':std.tolist(),'columns':cols,'targets':targets,'known_future_columns':future_cols,'split':[train_end,val_end,test_end],'epoch':epoch+1,'step':step,'stage':stage,'val_score':val_score,'selection_scale':a.selection_scale},stage_path)
            else:stale+=1
            set_train_mode()
            return stale>=a.patience
        for epoch in range(epochs):
            set_train_mode();sums={};n_batches=0
            for batch_idx,(x,y,fc) in enumerate(loaders[0]):
                if a.max_train_batches and batch_idx>=a.max_train_batches:break
                x=x.to(device);y=y.to(device);fc=fc.to(device) if cfg.future_cov_dim else None
                if hasattr(model,'before_batch'):model.before_batch()
                optimizer.zero_grad(set_to_none=True);out=model(x,fc)
                ls=model.losses(x,y,out,state_weight=a.state_weight,recon_weight=a.recon_weight,var_weight=a.var_weight,cov_weight=a.cov_weight,balance_weight=a.balance_weight,change_weight=a.change_weight,pattern_weight=a.pattern_weight,kl_weight=a.kl_weight,cosine_weight=a.cosine_weight,dist_weight=a.dist_weight,diffusion_weight=a.diffusion_weight,aux_enabled=(objective in ('joint','gate_frozen')),router_z_weight=a.router_z_weight,rollout_weight=a.rollout_weight,oracle_route_weight=a.oracle_route_weight,oracle_route_temp=a.oracle_route_temp,diversity_weight=a.diversity_weight,diversity_bandwidth=a.diversity_bandwidth,wta_weight=a.wta_weight,wta_epsilon=a.wta_epsilon)
                loss=ls['total']-ls['pinball'] if objective=='state' else ls['pinball'] if objective=='head' else ls['total']
                bad=bad|~torch.isfinite(loss.detach())   # checked at the next validation, so the step does not wait for the GPU
                loss.backward();grad_norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);optimizer.step();n_batches+=1;sums['grad_norm']=sums.get('grad_norm',0)+grad_norm.detach()
                if hasattr(model,'after_step'):model.after_step()
                for k,v in ls.items():sums[k]=sums.get(k,0)+(v.detach() if torch.is_tensor(v) else v)
                step+=1
                if a.eval_every and step%a.eval_every==0 and evaluate(epoch,sums,n_batches,True):
                    stop=True;break
            if not n_batches: raise RuntimeError('empty training loader')
            if stop:break
            if a.eval_every and step%a.eval_every==0:continue   # this step was just evaluated
            if evaluate(epoch,sums,n_batches,False):break
        ck=torch.load(stage_path,map_location=device,weights_only=False);model.load_state_dict(ck['model'])
        return ck['val_score']
    if hasattr(model,'pretrain'):
        def log_pretrain(row):
            history.append(row);print(json.dumps(row),flush=True);(path/'history.json').write_text(json.dumps(history,indent=2))
        model.pretrain(loaders[0],loaders[1],device,log=log_pretrain)
    if getattr(model,'training_free',False):
        # training-free adapters: no training, evaluate the given weights
        torch.save({'model':model.state_dict(),'model_kind':a.model,'config':asdict(cfg),'mean':mean.tolist(),'std':std.tolist(),'columns':cols,'targets':targets,'known_future_columns':future_cols,'split':[train_end,val_end,test_end],'epoch':0,'stage':'zero_shot','val_score':None},path/'best.pt')
    elif a.training=='pretrain_freeze_joint':
        # state pretraining -> decoder only on frozen states -> joint fine-tuning (backbone lr scaled by --backbone-lr-factor)
        run_stage('pretrain',a.pretrain_epochs,'state')
        head_best=run_stage('frozen_head',a.head_epochs,'head')
        run_stage('finetune',a.epochs,'joint',init_best=head_best)
    elif a.training in ('freeze','pretrain_joint','pretrain_router_frozen'):
        run_stage('pretrain',a.pretrain_epochs,'state')
        stage,objective={'freeze':('frozen_head','head'),'pretrain_joint':('finetune','joint'),'pretrain_router_frozen':('finetune_router_frozen','gate_frozen')}[a.training]
        run_stage(stage,a.epochs,objective)
    else:run_stage('joint',a.epochs,'joint')
    ckpt=torch.load(path/'best.pt',map_location=device,weights_only=False);model.load_state_dict(ckpt['model'])
    checkpoint_sha=hashlib.sha256((path/'best.pt').read_bytes()).hexdigest()
    common_meta={'dataset_sha256':digest,'checkpoint_sha256':checkpoint_sha,'targets':targets,'group_size':cfg.group_size,'split':[train_end,validation_end,val_end,test_end]}
    result={'test':metrics(model,loaders[2],device,tmean,tstd,path/'test_predictions.npz',ranges=ranges,provenance={**common_meta,'role':'test'},save_setting=a.save_predictions),'validation':metrics(model,loaders[1],device,tmean,tstd,ranges=ranges),'best_epoch':ckpt['epoch'],'inputs':cols,'targets':targets,'split':[train_end,validation_end,val_end,test_end],'config':asdict(cfg),'args':vars(a)}
    result['validation_selection']={'quantiles':list(selection),'scale':a.selection_scale,'mean_pinball':sum(result['validation']['pinball_each_normalized' if a.selection_scale=='normalized' else 'pinball_each'][i] for i in selection_indices)/len(selection_indices)};result['best_step']=ckpt.get('step')
    if a.model=='moe':
        from moqs.utils.moe_efficiency import parameter_report
        xb,_,fcb=next(iter(loaders[2]));result['parameters']=parameter_report(model,xb[:2].to(device),fcb[:2].to(device) if cfg.future_cov_dim else None)
    if cal_loader is not None:result['calibration']=metrics(model,cal_loader,device,tmean,tstd,path/'calibration_predictions.npz',ranges=ranges,provenance={**common_meta,'role':'calibration'},save_setting=a.save_predictions)
    (path/'metrics.json').write_text(json.dumps(result,indent=2));print('test mean pinball:',result['test']['mean_pinball'])
if __name__=='__main__':main()
