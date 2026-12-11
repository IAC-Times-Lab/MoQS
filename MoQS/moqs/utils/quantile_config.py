"""Quantile grids and shared evaluation helpers for reproducible experiments."""
from dataclasses import dataclass
import math

MAIN17 = (.01,.05,.10,.15,.20,.25,.30,.40,.50,.60,.70,.75,.80,.85,.90,.95,.99)
LEGACY7 = (.05,.10,.25,.50,.75,.90,.95)
BENCHMARK9 = (.10,.20,.30,.40,.50,.60,.70,.80,.90)
PRESETS = {'main17':MAIN17, 'legacy7':LEGACY7, 'benchmark9':BENCHMARK9}
STANDARD_COVERAGES = ('50','80','90','98')
TOL = 1e-6


@dataclass(frozen=True)
class IntervalSpec:
    label: str
    lower_index: int
    upper_index: int
    lower: float
    upper: float
    nominal: float


def parse_quantiles(value, require_median=True):
    if isinstance(value,str):
        key=value.strip().lower()
        value=PRESETS[key] if key in PRESETS else tuple(float(x.strip()) for x in value.split(',') if x.strip())
    result=tuple(float(x) for x in value)
    if not result or any(not math.isfinite(x) or x<=0 or x>=1 for x in result):
        raise ValueError('quantiles must be finite and strictly between 0 and 1')
    if any(b-a<=TOL for a,b in zip(result,result[1:])):
        raise ValueError('quantiles must be increasing and separated by more than 1e-6')
    if require_median and .5 not in result:
        raise ValueError('quantiles must include 0.5')
    return result


def find_indices(all_levels, requested):
    values=tuple(float(x) for x in all_levels)
    found=[];missing=[]
    for want in requested:
        matches=[i for i,v in enumerate(values) if abs(v-float(want))<=TOL]
        if len(matches)==1:found.append(matches[0])
        elif not matches:missing.append(float(want))
        else:raise ValueError(f'ambiguous quantile level {want}')
    return found,missing


def central_intervals(levels):
    """Available central intervals; missing or asymmetric tails are not invented."""
    levels=parse_quantiles(levels)
    result=[]
    for i,lo in enumerate(levels):
        if lo>=.5-TOL:break
        js,missing=find_indices(levels,(1-lo,))
        if missing:continue
        j=js[0]
        percent=round(100*(levels[j]-lo),4)
        label=f'{percent:.4f}'.rstrip('0').rstrip('.')
        result.append(IntervalSpec(label,i,j,lo,levels[j],percent/100.))
    return sorted(result,key=lambda x:x.nominal)


def group_summary(levels, values, requested):
    """Mean of already-computed per-level metrics, with no interpolation."""
    ids,missing=find_indices(levels,requested)
    return {'available':not missing, 'quantiles':list(requested), 'missing':missing,
            'mean':sum(float(values[i]) for i in ids)/len(ids) if not missing else None}
