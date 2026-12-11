"""Transparent CPAW variant; explicit convention, not author-code verified."""
import math
import torch
from moqs.utils.quantile_config import central_intervals, STANDARD_COVERAGES

def cpaw(y,q,taus,ranges):
    result={}
    for spec in central_intervals(taus):
        label=spec.label
        l=q[...,spec.lower_index];u=q[...,spec.upper_index]; cov=((y>=l)&(y<=u)).float().mean((0,1));width=(u-l).mean((0,1));mu=spec.nominal
        vals=[];pins=[]
        for i,r in enumerate(ranges):
            if r<=1e-12:vals.append(None);pins.append(None);continue
            pin=width[i].item()/float(r);gamma=float(cov[i].item()<mu)
            pins.append(pin);vals.append(pin*(1+gamma*math.exp(-(cov[i].item()-mu))))
        valid=[v for v in vals if v is not None]
        result[label]={'available':True,'cpaw_mean':sum(valid)/len(valid) if valid else None,'cpaw_per_variable':vals,'pinaw_per_variable':pins,'picp_per_variable':cov.tolist(),'normalization':'training target max minus min','gamma':'1 if PICP < nominal else 0','zero_range':'null, excluded from mean','reference':'QuantileFormer equation 21; conventions not verified against author code'}
    for label in STANDARD_COVERAGES:
        result.setdefault(label,{'available':False})
    return result
