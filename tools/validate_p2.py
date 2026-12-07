"""Validate audit and feature-only split invariants; do not load evaluation labels."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('concrete_splits',ROOT/'src/data/splits.py')
module=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=module
spec.loader.exec_module(module)
x=pd.read_parquet(ROOT/'data/processed/primary_features.parquet')
raw=pd.read_parquet(ROOT/'data/processed/all_records_audited.parquet')
sizes=pd.read_csv(ROOT/'results/p2_source_sizes.csv')
assert x.record_id.is_unique
assert not any(c in x.columns for c in ['strength_mpa','reported_strength','reported_gwp'])
assert x.total_mass.between(2000,2700).all()
assert x.w_b.between(.2,.9).all()
assert x.paste_vol.notna().all()
assert not x.synthetic.any()
assert not set(raw.loc[raw.synthetic,'record_id']).intersection(set(x.record_id))
assert not x.dataset_id.isin(['D4','D5','D6']).any()
mass=['cement','slag','fly_ash','silica_fume','other_scm','water','sp','coarse_agg','fine_agg','accelerator']
for _,group in raw[raw.primary_eligible].groupby('duplicate_key'):
    if len(group)>1:assert np.max(np.ptp(group[mass].to_numpy(),axis=0))<1e-6
assert (ROOT/'results/prereg_registration.json').exists()
registration=json.loads((ROOT/'results/prereg_registration.json').read_text())
registered_source=subprocess.run(['git','show',registration['git_commit']+':prereg.md'],cwd=ROOT,capture_output=True)
registered_body=registered_source.stdout if registered_source.returncode==0 else (ROOT/'env/prereg_registered_body.txt').read_bytes()
assert hashlib.sha256(registered_body).hexdigest()==registration['sha256']
assert (ROOT/'prereg.md').read_bytes().startswith(registered_body)
source_lookup=x.set_index('record_id').source_block
mix_lookup=x.set_index('record_id').mix_id
seeds=[20261104,20261105,20261106,20261107,20261108]
counts={'all_source_plans':0,'common_budget_plans':0,'finite_quantile_plans':0,'label_guard_denials':0}
for common in [False,True]:
    eligible=sizes[sizes.evaluation_eligible & (sizes.age28_unique_mixes.ge(11) if common else sizes.age28_unique_mixes.ge(1))]
    for seed in seeds:
        for source in eligible.source_block:
            p=module.make_source_plan(x,source,seed,trial_budget=10 if common else 0,common_k_population=common)
            fit,cal,test=map(set,[p.fit_record_ids,p.calibration_record_ids,p.test_record_ids])
            assert not fit&cal and not fit&test and not cal&test
            assert set(source_lookup.loc[list(fit)]).isdisjoint(source_lookup.loc[list(cal)])
            assert set(mix_lookup.loc[list(fit|cal)]).isdisjoint(mix_lookup.loc[list(test)])
            assert len(p.calibration_sources)==19 and p.finite_source_quantile_possible
            counts['common_budget_plans' if common else 'all_source_plans']+=1
            counts['finite_quantile_plans']+=int(p.finite_source_quantile_possible)
            guard=module.LabelAccess(ROOT/'data/processed/primary_labels.parquet',p)
            try:guard.read('fit',[next(iter(test))])
            except PermissionError:counts['label_guard_denials']+=1
            else:raise AssertionError('Held-source label access was not denied')
            try:guard.read('evaluation',[next(iter(test))])
            except PermissionError:counts['label_guard_denials']+=1
            else:raise AssertionError('Premature evaluation access was not denied')
counts.update(status='passed',evaluation_label_values_read=False,
              records_in_primary_features=len(x),unique_primary_mixes=int(x.mix_id.nunique()))
(ROOT/'results/p2_validation.json').write_text(json.dumps(counts,indent=2)+'\n')
print(json.dumps(counts,indent=2))
