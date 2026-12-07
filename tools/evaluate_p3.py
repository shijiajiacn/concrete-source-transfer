"""Evaluate fully frozen P3 predictions with explicit label roles.

This script never changes a predictor, search, factor, split or main-model choice.
It refuses a partial benchmark, so interim outcomes cannot steer later training.
"""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys
import subprocess
import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm,wilcoxon

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.data.splits import SourcePlan,LabelAccess
from src.models.gpu_regressors import Preprocessor
from src.conformal.lower_bounds import conformal_quantile,weighted_quantile,source_quantile


def stable_int(s):return int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)


def metrics_by_source(frame,y,mu,metadata):
    t=pd.DataFrame({'source':frame.source_block.to_numpy(),'y':y,'mu':mu})
    rows=[]
    for source,g in t.groupby('source',sort=True):
        e=g.mu.to_numpy()-g.y.to_numpy();v=g.y.to_numpy()
        rows.append(dict(**metadata,source=source,n=len(g),mse=float(np.mean(e**2)),
                         mae=float(np.mean(abs(e))),sum_y=float(v.sum()),sum_y2=float((v**2).sum())))
    return rows


def coverage_by_source(frame,y,mu,lower,metadata):
    rows=[]
    for source,positions in frame.reset_index(drop=True).groupby('source_block').indices.items():
        v=np.asarray(positions);margin=mu[v]-lower[v];finite=np.isfinite(lower[v])
        rows.append(dict(**metadata,source=source,n=len(v),covered=int((y[v]>=lower[v]).sum()),
            coverage=float(np.mean(y[v]>=lower[v])),infinite_lower=int((~finite).sum()),
            mean_margin=float(np.mean(margin)),median_margin=float(np.median(margin)),
            finite_mean_margin=float(np.mean(margin[finite])) if finite.any() else np.nan))
    return rows


def approximate_weights(fit,cal,test):
    from sklearn.linear_model import LogisticRegression
    pre=Preprocessor().fit(fit,np.zeros(len(fit)))
    a,b=pre.transform(cal),pre.transform(test)
    classifier=LogisticRegression(C=1.,max_iter=500,random_state=20261104)
    classifier.fit(np.concatenate([a,b]),np.r_[np.zeros(len(a)),np.ones(len(b))])
    def ratio(z):
        prob=classifier.predict_proba(z)[:,1].clip(1e-6,1-1e-6)
        return (prob/(1-prob)*len(a)/len(b)).clip(.05,20.)
    return ratio(a),ratio(b)


def bounds(bundle,main_name,features,plan):
    main=bundle[main_name].set_index('record_id')
    ens=bundle['deep_ens'].set_index('record_id')
    gp=bundle['gp'].set_index('record_id')
    quant=bundle['lgbm'].set_index('record_id')
    calids=list(plan.calibration_record_ids);testids=list(plan.test_record_ids)
    c=main.loc[calids];t=main.loc[testids]
    guard=LabelAccess(R/'data/processed/primary_labels.parquet',plan)
    yc=guard.read('calibration',calids)
    muc=c.mu.to_numpy();mut=t.mu.to_numpy()
    sc=ens.loc[calids,'sd'].to_numpy().clip(1.)
    st=ens.loc[testids,'sd'].to_numpy().clip(1.)
    scores=muc-yc
    out={'pooled_cp_source_cal':mut-conformal_quantile(scores),
         'pooled_cp_normalized':mut-conformal_quantile(scores/sc)*st,
         'cqr_source_cal':quant.loc[testids,'q05'].to_numpy()-conformal_quantile(quant.loc[calids,'q05'].to_numpy()-yc),
         'gp_quantile':gp.loc[testids,'mu'].to_numpy()-norm.ppf(.95)*gp.loc[testids,'sd'].to_numpy()}
    cbins=np.digitize(muc,[30,40,50,60]);tbins=np.digitize(mut,[30,40,50,60])
    mondrian=np.full(len(mut),-np.inf)
    for bin_id in range(5):
        selected=tbins==bin_id
        mondrian[selected]=mut[selected]-conformal_quantile(scores[cbins==bin_id])
    out['mondrian_source_cal']=mondrian
    f=features.set_index('record_id',drop=False)
    cw,tw=approximate_weights(f.loc[list(plan.fit_record_ids)],f.loc[calids],f.loc[testids])
    out['weighted_cp_approx']=mut-weighted_quantile(scores/sc,cw,tw)*st
    rng=np.random.default_rng((plan.seed+stable_int(plan.held_source))%(2**32))
    source_q,chosen=source_quantile(scores/sc,c.source_block.to_numpy(),rng)
    out['hcp_k0']=mut-source_q*st
    xgb=bundle['xgb'].set_index('record_id')
    xgb_scores=xgb.loc[calids,'mu'].to_numpy()-yc
    xgb_q=conformal_quantile(xgb_scores[chosen])
    out['xgb_hcp_k0']=xgb.loc[testids,'mu'].to_numpy()-xgb_q
    out['xgb_pooled_source_cal']=xgb.loc[testids,'mu'].to_numpy()-conformal_quantile(xgb_scores)
    return out,mut,dict(independent_calibration_sources=len(set(c.source_block)),
                       selected_calibration_record_ids=[calids[i] for i in chosen],
                       hcp_q=source_q,weight_policy='logistic feature ratios clipped [0.05,20], approximate only')


def summarise_predictions(table):
    rows=[]
    for (scheme,model,seed),g in table.groupby(['scheme','model','seed']):
        n=g.n.sum();mean_y=g.sum_y.sum()/n
        denom=g.sum_y2.sum()/n-mean_y**2
        weighted_mse=float((g.mse*g.n).sum()/n)
        source_mean=float((g.sum_y/g.n).mean())
        source_var=float((g.sum_y2/g.n).mean()-source_mean**2)
        rows.append(dict(scheme=scheme,model=model,seed=int(seed),n=int(n),sources=len(g),
            pooled_rmse=weighted_mse**.5,pooled_mae=float((g.mae*g.n).sum()/n),
            pooled_r2=1-weighted_mse/denom if denom>0 else np.nan,
            source_balanced_rmse=float(g.mse.mean()**.5),source_balanced_mae=float(g.mae.mean()),
            source_balanced_r2=1-float(g.mse.mean())/source_var if source_var>0 else np.nan))
    return pd.DataFrame(rows)


def summarise_coverage(table):
    rows=[]
    for (scheme,method,seed),g in table.groupby(['scheme','method','seed']):
        n=int(g.n.sum())
        rows.append(dict(scheme=scheme,method=method,seed=int(seed),sources=len(g),n=n,
            source_balanced_coverage=float(g.coverage.mean()),pooled_coverage=float(g.covered.sum()/n),
            mean_margin=float((g.mean_margin*g.n).sum()/n),source_balanced_margin=float(g.mean_margin.mean()),
            infinite_lower_fraction=float(g.infinite_lower.sum()/n)))
    return pd.DataFrame(rows)


def cluster_inference(table):
    t=table[table.scheme.eq('loso')]
    rows=[]
    for method,g in t.groupby('method'):
        by_source=g.groupby('source').coverage.mean()
        v=by_source.to_numpy();rng=np.random.default_rng(20261104)
        draws=v[rng.integers(0,len(v),size=(5000,len(v)))].mean(axis=1)
        delta=v-.95
        test=wilcoxon(delta,alternative='less',method='auto') if np.any(delta!=0) else None
        rows.append(dict(method=method,independent_sources=len(v),coverage_mean=float(v.mean()),
                         cluster_bootstrap_lower=float(np.quantile(draws,.025)),
                         cluster_bootstrap_upper=float(np.quantile(draws,.975)),
                         wilcoxon_below_095_p=float(test.pvalue) if test else 1.))
    return pd.DataFrame(rows)


def main():
    global Preprocessor
    parser=argparse.ArgumentParser();parser.add_argument('--supported-inputs',action='store_true');args=parser.parse_args()
    corrected=args.supported_inputs
    if corrected:
        from src.models.supported_inputs import SupportedPreprocessor
        Preprocessor=SupportedPreprocessor
    if (R/'results/p3_input_support_audit.json').exists() and not corrected:
        raise RuntimeError('Original ensemble preprocessing is under correction; use --supported-inputs after its grid finishes')
    manifest=json.loads((R/'results/p3_manifest.json').read_text())
    for name,digest in manifest['input_hashes'].items():
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest, f'Frozen P3 input changed: {name}'
    run=json.loads((R/'results/p3_job_state.json').read_text())
    assert run['status']=='completed' and run['completed']==manifest['model_jobs'] and not run['failed'], 'Refuse partial outcome analysis'
    random_state=R/'results/p3_randomcal_job_state.json'
    if not random_state.exists() or json.loads(random_state.read_text()).get('status')!='completed':
        # Also supports a shell launched before the additional comparator was registered.
        subprocess.run([sys.executable,str(R/'tools/run_p3_random_calibration.py')],cwd=R,check=True)
    random_run=json.loads(random_state.read_text())
    assert random_run['completed']==315 and not random_run['failed']
    paths=sorted((R/'results/p3').glob('*/plan.json'))
    assert len(paths)==manifest['outer_plans']
    if corrected:
        supported=json.loads((R/'results/p3_supported_job_state.json').read_text())
        assert supported['status']=='completed' and supported['completed']==650 and not supported['failed']
        supported_manifest=json.loads((R/'results/p3_supported_manifest.json').read_text())
        for n,h in supported_manifest['input_hashes'].items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h
    # Check the COMPLETE experiment before authorising even the first evaluation label.
    frozen=[]
    for path in paths:
        bundle_path=R/'results/p3_supported'/path.parent.name/'bundle_frozen.json' if corrected else path.parent/'bundle_frozen.json'
        b=json.loads(bundle_path.read_text())
        assert b['fingerprint']==(supported['fingerprint'] if corrected else manifest['fingerprint'])
        for name,digest in b['artifact_sha256'].items():
            artifact=R/name if corrected else path.parent/name
            assert hashlib.sha256(artifact.read_bytes()).hexdigest()==digest
        frozen.append(b)
    random_bundles=sorted((R/'results/p3_randomcal').glob('*/bundle_frozen.json'))
    assert len(random_bundles)==315
    for path in random_bundles:
        b=json.loads(path.read_text());assert b['fingerprint']==random_run['fingerprint']
        for name,digest in b['artifact_sha256'].items():
            assert hashlib.sha256((path.parent/name).read_bytes()).hexdigest()==digest
    recovery_records=[]
    for path in sorted((R/'results/p3').glob('*/gp/numerical_recovery/recovery.json')):
        recovery_records.append(dict(path=str(path.relative_to(R)),**json.loads(path.read_text())))
    (R/'results/p3_numerical_recoveries.json').write_text(json.dumps(recovery_records,indent=2)+'\n')
    failures=[]
    all_trial_files=[p for p in (R/'results/p3').glob('*/*/trial_*.json') if not corrected or p.parent.name not in ['gp','deep_ens']]
    if corrected:all_trial_files+=list((R/'results/p3_supported').glob('*/*/trial_*.json'))
    all_trial_files+=list((R/'results/p3_randomcal').glob('*/trial_*.json'))
    assert len(all_trial_files)==(manifest['model_jobs']+315)*20
    for file in all_trial_files:
        trial=json.loads(file.read_text())
        if trial['status']!='completed':failures.append({'path':str(file.relative_to(R)),'error':trial.get('error','unknown')})
    pd.DataFrame(failures,columns=['path','error']).to_csv(R/'results/p3_trial_failures.csv',index=False)
    access=dict(started_at_utc=datetime.now(timezone.utc).isoformat(),fingerprint=manifest['fingerprint'],
                all_prediction_bundles_verified=True,plans=len(paths),labels_authorised_after_freezing=True,
                evaluation_code_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in
                    ['tools/evaluate_p3.py','src/conformal/lower_bounds.py','tools/render_gate3.py']})
    (R/'results/p3_evaluation_authorisation.json').write_text(json.dumps(access,indent=2)+'\n')
    features=pd.read_parquet(R/'data/processed/primary_features.parquet')
    prediction_rows=[];coverage_rows=[];calibration_logs=[]
    for path,b in zip(paths,frozen):
        entry=json.loads(path.read_text());plan=SourcePlan(**entry['plan']);scheme=entry['scheme']
        bundle={name:pd.read_parquet((R/b['model_directories'][name] if corrected else path.parent/name)/'predictions.parquet')
                for name in manifest['config']['models']}
        guard=LabelAccess(R/'data/processed/primary_labels.parquet',plan,evaluation_enabled=True)
        testids=list(plan.test_record_ids);y=guard.read('evaluation',testids)
        for name,pred in bundle.items():
            t=pred.set_index('record_id').loc[testids].reset_index()
            prediction_rows.extend(metrics_by_source(t,y,t.mu.to_numpy(),dict(scheme=scheme,model=name,seed=plan.seed,outer_source=plan.held_source)))
        t=bundle[b['main_predictor']].set_index('record_id').loc[testids].reset_index()
        prediction_rows.extend(metrics_by_source(t,y,t.mu.to_numpy(),dict(scheme=scheme,model='inner_cv_selected',seed=plan.seed,outer_source=plan.held_source)))
        lower,mu,log=bounds(bundle,b['main_predictor'],features,plan)
        if scheme=='loso':
            folder=R/'results/p3_randomcal'/f'loso_{plan.seed}_{stable_int(plan.held_source):08x}'
            random_plan=SourcePlan(**json.loads((folder/'plan.json').read_text()))
            assert tuple(random_plan.test_record_ids)==tuple(plan.test_record_ids)
            rp=pd.read_parquet(folder/'predictions.parquet').set_index('record_id')
            random_guard=LabelAccess(R/'data/processed/primary_labels.parquet',random_plan)
            cy=random_guard.read('calibration',random_plan.calibration_record_ids)
            random_q=conformal_quantile(rp.loc[list(random_plan.calibration_record_ids),'mu'].to_numpy()-cy)
            lower['split_cp_random']=rp.loc[testids,'mu'].to_numpy()-random_q
            prediction_rows.extend(metrics_by_source(t,y,rp.loc[testids,'mu'].to_numpy(),
                dict(scheme=scheme,model='xgb_randomcal',seed=plan.seed,outer_source=plan.held_source)))
        for method,L in lower.items():
            centre=mu
            if method=='gp_quantile':centre=bundle['gp'].set_index('record_id').loc[testids,'mu'].to_numpy()
            elif method=='cqr_source_cal':centre=bundle['lgbm'].set_index('record_id').loc[testids,'mu'].to_numpy()
            elif method.startswith('xgb_'):centre=bundle['xgb'].set_index('record_id').loc[testids,'mu'].to_numpy()
            elif method=='split_cp_random':centre=rp.loc[testids,'mu'].to_numpy()
            coverage_rows.extend(coverage_by_source(t,y,centre,L,dict(scheme=scheme,method=method,seed=plan.seed,outer_source=plan.held_source)))
        calibration_logs.append(dict(scheme=scheme,source=plan.held_source,seed=plan.seed,main_predictor=b['main_predictor'],**log))
        print(f'evaluated {scheme} {plan.seed} {plan.held_source}',flush=True)
    predictions=pd.DataFrame(prediction_rows);coverage=pd.DataFrame(coverage_rows)
    predictive=summarise_predictions(predictions);covsummary=summarise_coverage(coverage)
    inference=cluster_inference(coverage)
    for name,frame in [('p3_predictive_by_source',predictions),('p3_coverage_by_source',coverage),
                       ('p3_predictive_by_seed',predictive),('p3_coverage_by_seed',covsummary),('p3_coverage_inference',inference)]:
        frame.to_csv(R/f'results/{name}.csv',index=False)
    (R/'results/p3_calibration_choices.json').write_text(json.dumps(calibration_logs,indent=2)+'\n')
    h1=inference[inference.method.eq('split_cp_random')].iloc[0]
    result=dict(status='completed',finished_at_utc=datetime.now(timezone.utc).isoformat(),fingerprint=manifest['fingerprint'],
        plans=manifest['outer_plans'],models=manifest['config']['models'],seeds=manifest['config']['seeds'],
        H1=dict(method='split_cp_random',independent_sources=int(h1.independent_sources),coverage=float(h1.coverage_mean),
                bootstrap_95=[float(h1.cluster_bootstrap_lower),float(h1.cluster_bootstrap_upper)],
                assessment='undercoverage_supported' if h1.cluster_bootstrap_upper<.95 else 'not_established_below_nominal',
                wilcoxon_one_sided_p=float(h1.wilcoxon_below_095_p)),
        additional_randomcal_model_jobs=315,total_search_trials=len(all_trial_files),failed_search_trials=len(failures),
        input_policy='training_constant_projection_v2' if corrected else 'original_v1',supported_input_refits=650 if corrected else 0,
        final_fit_float64_recoveries=len(recovery_records),
        caveats=['Marginal source/observation coverage, not arbitrary source-conditional assurance',
                 'Five seeds and repeated observations do not create additional independent sources',
                 'Diagnostic outer test populations differ across random/group/source schemes',
                 'Estimated density-ratio baseline has no claimed exact finite-sample guarantee',
                 'Infinite bounds and failed trials are retained'])
    (R/'results/p3_summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
