"""Release completed E1 with an audited order deviation; leave formal E2 blinded."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr,wilcoxon

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
from src.data.splits import SourcePlan,LabelAccess
from run_p3 import write_json,parameters,stable_int
from run_p3_random_calibration import make_tasks
from evaluate_p3 import metrics_by_source,summarise_predictions


def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def main():
    manifest=json.loads((R/'results/p3_manifest.json').read_text())
    state=json.loads((R/'results/p3_job_state.json').read_text())
    assert state['status']=='completed' and state['completed']==1950 and state['failed']==0
    for name,h in manifest['input_hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
    x=pd.read_parquet(R/'data/processed/primary_features.parquet')
    sizes=pd.read_csv(R/'results/p2_source_sizes.csv');eligible=set(sizes.loc[sizes.evaluation_eligible,'source_block'])
    cfg=manifest['config'];paths=sorted((R/'results/p3').glob('*/plan.json'));assert len(paths)==325
    bundle_digests={}
    for path in paths:
        freeze=json.loads((path.parent/'bundle_frozen.json').read_text())
        assert freeze['fingerprint']==manifest['fingerprint']
        for name,h in freeze['artifact_sha256'].items():assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest()==h
        bundle_digests[str(path.parent.relative_to(R))]=digest(freeze)
    queued=[]
    from dataclasses import asdict
    for p,_ in make_tasks(x,sizes,cfg,'freeze-only'):
        queued.append(dict(source=p.held_source,seed=p.seed,plan_sha256=digest(asdict(p)),
             draws=parameters('xgb',p.seed+stable_int(p.held_source+'xgb'),20)))
    write_json(R/'results/p3_e1_frozen_randomcal_grid.json',queued)
    registration=dict(registered_at_utc=datetime.now(timezone.utc).isoformat(),
         scope='E1 only; original-grid complete; release order deviation declared',
         original_run_fingerprint=manifest['fingerprint'],bundles=bundle_digests,
         queued_randomcal_grid_sha256=digest(queued),
         artifact_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in
            ['tools/review_p3_e1.py','tools/run_p3_random_calibration.py','configs/p3_benchmark.yaml',
             'prereg_P3_interim_E1_review_addendum.md']},formal_E2_not_released=True)
    registration_path=R/'results/p3_e1_review_authorisation.json'
    if registration_path.exists():
        old=json.loads(registration_path.read_text())
        for key in ['original_run_fingerprint','bundles','queued_randomcal_grid_sha256','artifact_sha256']:assert old[key]==registration[key]
    else:write_json(registration_path,registration)
    # First E1 held-out label read occurs below this registration boundary.
    rows=[];row_predictions=[];ranks=[]
    for path in paths:
        d=json.loads(path.read_text());p=SourcePlan(**d['plan']);scheme=d['scheme']
        frozen=json.loads((path.parent/'bundle_frozen.json').read_text());ids=list(p.test_record_ids)
        y=LabelAccess(R/'data/processed/primary_labels.parquet',p,evaluation_enabled=True).read('evaluation',ids)
        candidates=[]
        for model in cfg['models']:
            pred=pd.read_parquet(path.parent/model/'predictions.parquet').set_index('record_id').loc[ids].reset_index()
            meta=dict(scheme=scheme,model=model,seed=p.seed,outer_source=p.held_source)
            rows.extend(metrics_by_source(pred,y,pred.mu.to_numpy(),meta))
            z=pred[['record_id','source_block','mix_id','age_d','mu']].copy()
            z['strength_mpa']=y;z['model']=model;z['seed']=p.seed;z['scheme']=scheme
            row_predictions.append(z)
            cv=json.loads((path.parent/model/'chosen_parameters.json').read_text())['inner_source_balanced_MSE']
            mse=float(np.mean((pred.mu.to_numpy()-y)**2))
            candidates.append((model,cv,mse))
            if model==frozen['main_predictor']:
                rows.extend(metrics_by_source(pred,y,pred.mu.to_numpy(),dict(meta,model='inner_cv_selected')))
        if scheme=='loso':
            a=np.array([v[1] for v in candidates]);b=np.array([v[2] for v in candidates]);i=int(a.argmin())
            ranks.append(dict(source=p.held_source,seed=p.seed,selected_model=candidates[i][0],
                hindsight_best_model=candidates[int(b.argmin())][0],
                within_source_rank_correlation=float(spearmanr(a,b).statistic),
                selected_MSE=float(b[i]),hindsight_best_MSE=float(b.min()),
                selected_test_rank=int(1+np.sum(b<b[i])),
                oracle_warning='hindsight model selection is descriptive and not deployable'))
        print('E1 evaluated',scheme,p.seed,p.held_source,flush=True)
    source=pd.DataFrame(rows);pred=pd.concat(row_predictions,ignore_index=True)
    source.to_csv(R/'results/e1_review_by_source.csv',index=False)
    summarise_predictions(source).to_csv(R/'results/e1_review_by_seed.csv',index=False)
    summarise_predictions(source[source.source.isin(eligible)]).to_csv(R/'results/e1_review_common_sources_by_seed.csv',index=False)
    pred.to_parquet(R/'results/e1_review_predictions.parquet',index=False)
    pd.DataFrame(ranks).to_csv(R/'results/e1_review_model_ranks.csv',index=False)
    # Same-observation comparisons, with inclusion determined from IDs alone.
    matched=[]
    for scheme in ['random_rows','mix_grouped']:
        for seed in cfg['seeds']:
            for model in cfg['models']:
                a=pred[pred.scheme.eq(scheme)&pred.seed.eq(seed)&pred.model.eq(model)]
                b=pred[pred.scheme.eq('loso')&pred.seed.eq(seed)&pred.model.eq(model)]
                m=a.merge(b,on='record_id',suffixes=('_diagnostic','_loso'))
                assert np.allclose(m.strength_mpa_diagnostic,m.strength_mpa_loso)
                for src,g in m.groupby('source_block_loso'):
                    yd=g.strength_mpa_loso.to_numpy()
                    matched.append(dict(diagnostic_scheme=scheme,seed=seed,model=model,source=src,n=len(g),
                        diagnostic_MSE=float(np.mean((g.mu_diagnostic.to_numpy()-yd)**2)),
                        loso_MSE=float(np.mean((g.mu_loso.to_numpy()-yd)**2))))
    matched=pd.DataFrame(matched);matched.to_csv(R/'results/e1_review_matched_rows.csv',index=False)
    # Exploratory source-level inference: average seeds first, bootstrap sources.
    infer=[]
    for (scheme,model),g in matched.groupby(['diagnostic_scheme','model']):
        paired=g.groupby('source')[['diagnostic_MSE','loso_MSE']].mean()
        dv=paired.loso_MSE.to_numpy()-paired.diagnostic_MSE.to_numpy()
        rng=np.random.default_rng(20261104)
        boot=dv[rng.integers(0,len(dv),(5000,len(dv)))].mean(axis=1)
        infer.append(dict(diagnostic_scheme=scheme,model=model,independent_sources=len(dv),
            diagnostic_source_RMSE=float(np.sqrt(paired.diagnostic_MSE.mean())),
            loso_source_RMSE=float(np.sqrt(paired.loso_MSE.mean())),
            mean_MSE_increase=float(dv.mean()),bootstrap_MSE_increase_lower=float(np.quantile(boot,.025)),
            bootstrap_MSE_increase_upper=float(np.quantile(boot,.975)),
            paired_wilcoxon_p=float(wilcoxon(dv).pvalue) if np.any(dv!=0) else 1.,exploratory=True))
    pd.DataFrame(infer).to_csv(R/'results/e1_review_matched_inference.csv',index=False)
    write_json(R/'results/e1_review_status.json',dict(status='completed',finished_at_utc=datetime.now(timezone.utc).isoformat(),
        original_model_jobs=1950,outer_plans=325,seeds=cfg['seeds'],formal_H1_and_E2='pending_315_randomcal_jobs',
        release_order_deviation='prereg_P3_interim_E1_review_addendum.md',new_innovation_hypotheses='exploratory'))


if __name__=='__main__':main()
