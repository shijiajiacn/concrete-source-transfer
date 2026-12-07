"""Synthetic tests of one-sided evaluation, roles and unequal-source aggregation."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
import evaluate_p3 as evaluator
from src.data.splits import SourcePlan
from src.models.gpu_regressors import FEATURES

def main():
    fitids=[f'f{i}' for i in range(30)];calids=[f'c{i}' for i in range(38)];testids=['t0','t1']
    ids=fitids+calids+testids
    frame=pd.DataFrame(np.ones((len(ids),len(FEATURES))),columns=FEATURES)
    frame['record_id']=ids;frame['mix_id']=ids
    frame['source_block']=['fit']*30+[f'cal{i//2}' for i in range(38)]+['held']*2
    plan=SourcePlan('held',20261104,0,tuple(fitids),tuple(calids),tuple(testids),tuple(f'cal{i}' for i in range(19)),(),True)
    class FakeAccess:
        def __init__(self,*args,**kwargs):pass
        def read(self,role,requested):
            assert role=='calibration' and list(requested)==calids
            return np.full(38,40.)
    original=evaluator.LabelAccess;evaluator.LabelAccess=FakeAccess
    base=frame[['record_id','source_block','mix_id','age_d']].copy()
    base['mu']=40.;base['sd']=2.;base['q05']=35.;base['q95']=45.
    bundle={name:base.copy() for name in ['xgb','xgb_mono','lgbm','cat','gp','deep_ens']}
    lower,mu,log=evaluator.bounds(bundle,'xgb',frame,plan)
    evaluator.LabelAccess=original
    assert len(log['selected_calibration_record_ids'])==19
    for name in ['pooled_cp_source_cal','pooled_cp_normalized','cqr_source_cal','hcp_k0','xgb_hcp_k0']:
        assert np.allclose(lower[name],40.),name
    assert np.allclose(lower['gp_quantile'],40.-1.6448536269514722*2)
    assert np.allclose(lower['mondrian_source_cal'],40.)
    # Moving only evaluation predictions into an empty observable bin must abstain.
    bundle['xgb'].loc[bundle['xgb'].record_id.isin(testids),'mu']=100.
    lower,_,_=with_fake(evaluator,bundle,frame,plan,FakeAccess)
    assert np.isneginf(lower['mondrian_source_cal']).all()
    t=pd.DataFrame([dict(scheme='loso',model='x',seed=1,source='a',n=1,mse=100.,mae=10.,sum_y=10.,sum_y2=100.),
                    dict(scheme='loso',model='x',seed=1,source='b',n=99,mse=1.,mae=1.,sum_y=1980.,sum_y2=39600.)])
    s=evaluator.summarise_predictions(t).iloc[0]
    assert np.isclose(s.pooled_rmse,np.sqrt(1.99))
    assert np.isclose(s.source_balanced_rmse,np.sqrt(50.5))
    coverage=evaluator.coverage_by_source(pd.DataFrame({'source_block':['a','a']}),
         np.array([40.,39.]),np.array([40.,40.]),np.array([-np.inf,40.]),dict(method='test'))[0]
    assert coverage['covered']==1 and coverage['infinite_lower']==1 and np.isinf(coverage['mean_margin'])
    out=dict(status='passed',purpose='synthetic evaluator checks, no actual test labels read',
             checks=['calibration-only bounds access','one-sided score sign','GP observation quantile',
                     'empty Mondrian-bin abstention','unequal-source aggregation','infinite-bound retention'])
    (R/'results/p3_evaluator_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)


def with_fake(module,bundle,frame,plan,access):
    old=module.LabelAccess;module.LabelAccess=access
    try:return module.bounds(bundle,'xgb',frame,plan)
    finally:module.LabelAccess=old


if __name__=='__main__':main()
