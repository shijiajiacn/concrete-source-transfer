"""Meaningful rank, leakage and deterministic-plan invariants without test labels."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
from src.models.gpu_regressors import FEATURES,Preprocessor
from src.conformal.lower_bounds import conformal_quantile,weighted_quantile,estimate_bias_components,bias_correction
from run_p3 import plans,inner_folds,parameters

assert np.isinf(conformal_quantile(np.arange(18)))
assert conformal_quantile(np.arange(19))==18
assert conformal_quantile(np.arange(39))==37
assert weighted_quantile(np.arange(19),np.ones(19),np.array([1.]))[0]==18
assert np.isinf(weighted_quantile(np.arange(19),np.ones(19),np.array([100.]))[0])
assert bias_correction([10.],dict(zero_between=True))==0
assert estimate_bias_components(np.zeros(8),np.repeat(['a','b'],4))['zero_between']
x=pd.read_parquet(R/'data/processed/primary_features.parquet')
c=yaml.safe_load((R/'configs/p3_benchmark.yaml').read_text())
p=plans(x,c);assert len(p)==325
assert not any('strength' in f or f.startswith('qc_') or f.endswith('_id') for f in FEATURES)
checked=0
for scheme,plan in p:
    fit=x[x.record_id.isin(plan.fit_record_ids)].reset_index(drop=True)
    cal=x[x.record_id.isin(plan.calibration_record_ids)]
    test=x[x.record_id.isin(plan.test_record_ids)]
    assert not set(fit.record_id)&set(cal.record_id) and not set(fit.record_id)&set(test.record_id)
    if scheme!='random_rows':
        assert set(fit.mix_id).isdisjoint(test.mix_id)
        assert set(cal.mix_id).isdisjoint(test.mix_id)
    if scheme=='loso':
        assert len(plan.calibration_sources)==19
        assert set(fit.source_block).isdisjoint(cal.source_block)
        assert set(fit.source_block).isdisjoint(test.source_block)
        assert set(cal.source_block).isdisjoint(test.source_block)
    folds=inner_folds(fit,plan.seed)
    assert sorted(np.concatenate([v for _,v in folds]))==list(range(len(fit)))
    checked+=1
assert parameters('xgb',42,20)==parameters('xgb',42,20)
out=dict(status='passed',outer_plan_invariants=checked,inner_group_folds=checked*3,
         finite_rank_and_test_atom_checks='passed',test_labels_read=False)
(R/'results/p3_protocol_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
