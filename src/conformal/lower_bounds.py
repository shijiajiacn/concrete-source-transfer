"""One-sided finite-sample ranks; infinities are preserved, never clipped away."""
import numpy as np


def conformal_quantile(scores,alpha=.05):
    scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or np.isnan(scores).any():raise ValueError('Scores must be a non-NaN vector')
    rank=int(np.ceil((len(scores)+1)*(1-alpha)-1e-12))
    if rank>len(scores):return float('inf')
    if rank<1:raise ValueError('Invalid conformal rank')
    return float(np.partition(scores,rank-1)[rank-1])


def weighted_quantile(scores,weights,test_weights,alpha=.05):
    """Include each test point's weight as an atom at +infinity.

    Validity requires appropriate true density ratios and sampling assumptions;
    a learned classifier weight is explicitly an empirical approximation.
    """
    s,w=np.asarray(scores,float),np.asarray(weights,float)
    tw=np.asarray(test_weights,float)
    if len(s)!=len(w) or not np.isfinite(w).all() or np.any(w<0) or np.any(tw<=0):
        raise ValueError('Invalid weights')
    order=np.argsort(s);s,w=s[order],w[order]
    cumulative=np.cumsum(w)
    thresholds=(w.sum()+tw)*(1-alpha)
    index=np.searchsorted(cumulative,thresholds,side='left')
    out=np.full(len(tw),np.inf)
    finite=index<len(s);out[finite]=s[index[finite]]
    return out


def source_quantile(scores,sources,rng,alpha=.05):
    scores=np.asarray(scores,float);sources=np.asarray(sources)
    chosen=[rng.choice(np.flatnonzero(sources==s)) for s in sorted(set(sources))]
    return conformal_quantile(scores[chosen],alpha),chosen


def estimate_bias_components(residuals,sources):
    """Fit-only method-of-moments shrinkage, including the zero-between limit."""
    import pandas as pd
    t=pd.DataFrame({'e':residuals,'source':sources}).groupby('source').e.agg(['mean','var','count'])
    t=t[t['count']>=2]
    if len(t)<2:return dict(within=0.,between=0.,lambda_value=None,zero_between=True)
    within=float(((t['count']-1)*t['var']).sum()/(t['count']-1).sum())
    between=max(0.,float(t['mean'].var(ddof=1)-(within/t['count']).mean()))
    return dict(within=within,between=between,lambda_value=within/between if between>0 else None,zero_between=between==0)


def bias_correction(trial_residuals,components):
    if len(trial_residuals)==0 or components['zero_between']:return 0.
    k=len(trial_residuals)
    return k/(k+components['lambda_value'])*float(np.mean(trial_residuals))
