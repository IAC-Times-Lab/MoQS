"""Forecast using history and, only when configured, explicitly known future covariates."""
import argparse
import numpy as np
import pandas as pd
import torch
from moqs.model import Config,Model
from baselines.reference import Baseline
from moqs.data.ts_data import read_csv
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--csv',required=True);p.add_argument('--data-format',choices=['wide','dag'],default='wide');p.add_argument('--future-csv',default='');p.add_argument('--out',default='forecast.csv');p.add_argument('--device',default='cpu');a=p.parse_args()
c=torch.load(a.checkpoint,map_location=a.device,weights_only=False);cfg=Config(**c['config']);df=read_csv(a.csv,a.data_format);x=df[c['columns']].to_numpy(dtype=np.float32)
if len(x)<cfg.context or not np.isfinite(x[-cfg.context:]).all():raise ValueError('Not enough valid observed input rows')
mu=np.asarray(c['mean'],dtype=np.float32);sd=np.asarray(c['std'],dtype=np.float32);x=(x[-cfg.context:]-mu)/sd
fc=None
if cfg.future_cov_dim:
    if not a.future_csv:raise ValueError('--future-csv is required for this checkpoint')
    fcols=c['known_future_columns'];future=pd.read_csv(a.future_csv)
    if len(future)!=cfg.horizon:raise ValueError('future CSV must contain exactly H rows in forecast order')
    arr=future[fcols].to_numpy(dtype=np.float32)
    if not np.isfinite(arr).all():raise ValueError('future covariates must be finite')
    ids=[c['columns'].index(k) for k in fcols];fc=torch.from_numpy(((arr-mu[ids])/sd[ids])[None]).to(a.device)
model=(Model(cfg) if c.get('model_kind','moe')=='moe' else Baseline(cfg,c['model_kind'])).to(a.device);model.load_state_dict(c['model']);model.eval();target_ids=np.asarray(cfg.target_indices,dtype=int)
with torch.no_grad():q=model(torch.from_numpy(x).unsqueeze(0).to(a.device),fc)['quantiles'][0].cpu().numpy()*sd[target_ids][None,:,None]+mu[target_ids][None,:,None]
rows=[{'horizon':h+1,'variable':name,'quantile':tau,'prediction':float(q[h,j,i])} for h in range(cfg.horizon) for j,name in enumerate(c.get('targets',c['columns'])) for i,tau in enumerate(cfg.quantiles)]
pd.DataFrame(rows).to_csv(a.out,index=False);print('Saved',a.out)
