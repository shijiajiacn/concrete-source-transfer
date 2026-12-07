"""Exploratory calibration for candidates reachable by the actual decision rule.

Fixed positive scales, fixed native target, q>=0, and deterministic cost/id ties.
No outcome enters the reachable-set construction.
"""
import numpy as np
from src.conformal.lower_bounds import conformal_quantile


def reachable_indices(mean,scale,cost,target):
    mean,scale,cost=map(lambda x:np.asarray(x,float),(mean,scale,cost))
    if not (len(mean)==len(scale)==len(cost)):raise ValueError('Array length mismatch')
    if np.any(scale<=0) or not np.isfinite(np.r_[mean,scale,cost]).all():raise ValueError('Finite inputs/positive scales required')
    surplus=(mean-target)/scale
    order=np.lexsort((np.arange(len(cost)),cost))
    result=[];best=-np.inf
    for i in order:
        if surplus[i]>=0 and surplus[i]>best:result.append(int(i))
        best=max(best,surplus[i])
    return np.array(result,dtype=int)


def choose(mean,scale,cost,target,q):
    if q<0:raise ValueError('The registered reachable family assumes nonnegative q')
    eligible=np.flatnonzero(np.asarray(mean)-q*np.asarray(scale)>=target)
    if not len(eligible):return None
    return int(eligible[np.lexsort((eligible,np.asarray(cost)[eligible]))[0]])


def source_score(mean,scale,cost,outcome,target,reachable=True):
    ids=reachable_indices(mean,scale,cost,target) if reachable else np.arange(len(mean))
    if not len(ids):return -np.inf
    return float(np.max((np.asarray(mean)[ids]-np.asarray(outcome)[ids])/np.asarray(scale)[ids]))


def calibrate(source_scores,alpha=.05):
    return max(0.,conformal_quantile(source_scores,alpha))
