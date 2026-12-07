"""Resumable nested GPU benchmark. This process NEVER reads evaluation labels.

All prediction arrays and the CV-selected main predictor are frozen before the
separate evaluator can authorise held-source label access.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data.splits import SourcePlan,LabelAccess,make_source_plan
from src.models.gpu_regressors import MODEL_NAMES,FEATURES


def utc():return datetime.now(timezone.utc).isoformat()


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def write_frame(path,frame):
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    frame.to_parquet(tmp,index=False);tmp.replace(path)


def stable_int(s):return int(hashlib.sha256(str(s).encode()).hexdigest()[:8],16)


def run_fingerprint(config):
    hashes={}
    for name in ['src/models/gpu_regressors.py','src/data/splits.py','tools/run_p3.py',
                 'configs/p3_benchmark.yaml','data/processed/primary_features.parquet',
                 'data/processed/primary_labels.parquet','prereg.md']:
        hashes[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),hashes


def plans(features,config):
    sizes=pd.read_csv(ROOT/'results/p2_source_sizes.csv')
    eligible=sorted(sizes.loc[sizes.evaluation_eligible,'source_block'])
    result=[]
    for seed in config['seeds']:
        for scheme in config['outer_schemes']:
            if scheme=='loso':
                for source in eligible:
                    plan=make_source_plan(features,source,seed)
                    result.append((scheme,plan))
                continue
            rng=np.random.default_rng(seed)
            units=features.record_id.to_numpy() if scheme=='random_rows' else np.array(sorted(features.mix_id.unique()))
            units=rng.permutation(units);n=len(units)
            ntest=int(np.ceil(n*.2));ncal=int(np.ceil(n*.2))
            test_units=set(units[:ntest]);cal_units=set(units[ntest:ntest+ncal])
            selector=features.record_id if scheme=='random_rows' else features.mix_id
            test=features[selector.isin(test_units)]
            cal=features[selector.isin(cal_units)]
            fit=features[~selector.isin(test_units|cal_units)]
            plan=SourcePlan(scheme,seed,0,tuple(fit.record_id),tuple(cal.record_id),tuple(test.record_id),
                            tuple(sorted(cal.source_block.unique())),(),False)
            result.append((scheme,plan))
    return result


def inner_folds(frame,seed,nfolds=3):
    from sklearn.model_selection import GroupKFold
    cv=GroupKFold(n_splits=nfolds,shuffle=True,random_state=seed)
    folds=[]
    for train,val in cv.split(frame,groups=frame.source_block):
        # Even in permissive outer diagnostics the inner validation mixes are purged.
        val_mixes=frame.iloc[val].mix_id.to_numpy()
        train=train[~np.isin(frame.iloc[train].mix_id.to_numpy(),val_mixes)]
        assert len(train)>0 and len(val)>0
        assert set(frame.iloc[train].source_block).isdisjoint(frame.iloc[val].source_block)
        assert set(frame.iloc[train].mix_id).isdisjoint(frame.iloc[val].mix_id)
        folds.append((train,val))
    return folds


def parameters(name,seed,count):
    import optuna
    from src.models.gpu_regressors import suggest
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study=optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=int(seed)%(2**32)))
    choices=[]
    for _ in range(count):
        trial=study.ask();choices.append(suggest(name,trial));study.tell(trial,0.)
    return choices


def init_worker():
    global X
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from src.models.gpu_regressors import require_cuda
    require_cuda()
    X=pd.read_parquet(ROOT/'data/processed/primary_features.parquet').set_index('record_id',drop=False)


def model_job(task):
    """Each task is one entire outer-plan/model search + final fit."""
    from src.models.gpu_regressors import GPURegressor
    scheme,pdict,name,fingerprint,config=task
    plan=SourcePlan(**pdict)
    plan_key=f'{scheme}_{plan.seed}_{stable_int(plan.held_source):08x}'
    out=ROOT/'results/p3'/plan_key/name
    out.mkdir(parents=True,exist_ok=True)
    status_path=out/'state.json'
    old=json.loads(status_path.read_text()) if status_path.exists() else {}
    if old and old.get('fingerprint')!=fingerprint:
        raise RuntimeError(f'Refuse incompatible checkpoint: {out}')
    if old.get('status')=='completed':return old
    state=dict(status='running',started_at_utc=old.get('started_at_utc',utc()),pid=os.getpid(),
               fingerprint=fingerprint,scheme=scheme,source=plan.held_source,seed=plan.seed,model=name,
               completed_trials=0,total_trials=config['optuna_trials'],current_step='prepare_inner_folds')
    started=time.monotonic()
    try:
        write_json(status_path,state)
        fit=X.loc[list(plan.fit_record_ids)].reset_index(drop=True)
        guard=LabelAccess(ROOT/'data/processed/primary_labels.parquet',plan)
        y=guard.read('fit',fit.record_id)
        folds=inner_folds(fit,plan.seed,config['inner_source_folds'])
        choices=parameters(name,plan.seed+stable_int(plan.held_source+name),config['optuna_trials'])
        write_json(out/'search_space_draws.json',choices)
        best_score=float('inf');best=None;fits_done=0
        for j,params in enumerate(choices):
            trial_path=out/f'trial_{j:02d}.json'
            if trial_path.exists():
                result=json.loads(trial_path.read_text())
            else:
                state.update(current_step='inner_CV',trial=j+1,fold=0,updated_at_utc=utc())
                write_json(status_path,state)
                pred=np.full(len(fit),np.nan);sd=np.full(len(fit),np.nan)
                before=time.monotonic()
                try:
                    for f,(tr,va) in enumerate(folds):
                        state.update(fold=f+1,updated_at_utc=utc());write_json(status_path,state)
                        m=GPURegressor(name,params,plan.seed+f).fit(fit.iloc[tr],y[tr])
                        pred[va],sd[va]=m.predict(fit.iloc[va]);m.close();fits_done+=1
                    errors=pd.DataFrame({'source':fit.source_block,'error':(pred-y)**2})
                    score=float(errors.groupby('source').error.mean().mean())
                    result=dict(trial=j,params=params,status='completed',source_balanced_MSE=score,
                                seconds=time.monotonic()-before,training_fits=len(folds))
                    if score<best_score:
                        oof=fit[['record_id','source_block','mix_id']].copy()
                        oof['mu']=pred;oof['sd']=sd;oof['fit_strength_mpa']=y
                        write_frame(out/'best_oof.parquet',oof)
                except Exception as exc:
                    result=dict(trial=j,params=params,status='failed',error=str(exc),
                                traceback=traceback.format_exc(),seconds=time.monotonic()-before)
                write_json(trial_path,result)
            if result['status']=='completed' and result['source_balanced_MSE']<best_score:
                best_score=result['source_balanced_MSE'];best=result
            state.update(completed_trials=j+1,updated_at_utc=utc());write_json(status_path,state)
        if best is None:raise RuntimeError('Every preregistered hyperparameter trial failed')
        # The best OOF file must correspond to the complete saved trial sequence.
        # Interrupted runs can stop after writing a better OOF but before its trial JSON;
        # that trial is deterministically replayed on resume.
        state.update(current_step='final_fit',best_cv_MSE=best_score,updated_at_utc=utc());write_json(status_path,state)
        write_json(out/'chosen_parameters.json',dict(params=best['params'],inner_source_balanced_MSE=best_score,
            selection_rule='lowest inner-source CV MSE only',evaluation_labels_accessed=False))
        ids=list(plan.fit_record_ids)+list(plan.calibration_record_ids)+list(plan.test_record_ids)
        frame=X.loc[ids]
        m=GPURegressor(name,best['params'],plan.seed).fit(fit,y)
        mu,sd=m.predict(frame);m.close();fits_done+=1
        predictions=frame[['record_id','source_block','mix_id','age_d']].copy().reset_index(drop=True)
        predictions['role']=['fit']*len(fit)+['calibration']*len(plan.calibration_record_ids)+['evaluation']*len(plan.test_record_ids)
        predictions['mu']=mu;predictions['sd']=sd
        if name=='lgbm':
            for quantile in [.05,.95]:
                state.update(current_step=f'quantile_{quantile}',updated_at_utc=utc());write_json(status_path,state)
                m=GPURegressor(name,best['params'],plan.seed,quantile=quantile).fit(fit,y)
                predictions[f'q{int(quantile*100):02d}']=m.predict(frame)[0];m.close();fits_done+=1
        write_frame(out/'predictions.parquet',predictions)
        state.update(status='completed',current_step='predictions_frozen_no_test_labels_read',
                     finished_at_utc=utc(),updated_at_utc=utc(),elapsed_this_invocation_seconds=time.monotonic()-started,
                     best_cv_MSE=best_score,successful_trials=sum(json.loads(p.read_text())['status']=='completed' for p in out.glob('trial_*.json')),
                     fits_this_invocation=fits_done,evaluation_labels_accessed=False)
        write_json(status_path,state)
        return state
    except Exception as exc:
        state.update(status='failed',error=str(exc),traceback=traceback.format_exc(),updated_at_utc=utc())
        write_json(status_path,state)
        return state


def prepare(config):
    features=pd.read_parquet(ROOT/'data/processed/primary_features.parquet')
    fp,hashes=run_fingerprint(config)
    items=plans(features,config)
    tasks=[]
    for scheme,plan in items:
        key=f'{scheme}_{plan.seed}_{stable_int(plan.held_source):08x}'
        target=ROOT/'results/p3'/key/'plan.json'
        obj={'scheme':scheme,'plan':asdict(plan),'fingerprint':fp}
        if target.exists():
            previous=json.loads(target.read_text())
            expected=json.loads(json.dumps(obj))
            if previous!=expected:
                assert {k:v for k,v in previous.items() if k!='fingerprint'}=={k:v for k,v in expected.items() if k!='fingerprint'}
                if list(target.parent.glob('*/state.json')):
                    raise RuntimeError('Cannot change fingerprint after real training begins')
                write_json(target,obj)
        else:write_json(target,obj)
        for name in config['models']:tasks.append((scheme,asdict(plan),name,fp,config))
    summary=dict(prepared_at_utc=utc(),fingerprint=fp,input_hashes=hashes,config=config,
                 outer_plans=len(items),model_jobs=len(tasks),planned_inner_fits=len(tasks)*config['optuna_trials']*config['inner_source_folds'],
                 schemes={s:sum(t[0]==s for t in items) for s in config['outer_schemes']},
                 primary_feature_columns=FEATURES,evaluation_labels_accessed=False)
    write_json(ROOT/'results/p3_manifest.json',summary)
    return tasks,summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--workers',type=int);parser.add_argument('--job-limit',type=int)
    args=parser.parse_args()
    config=yaml.safe_load((ROOT/'configs/p3_benchmark.yaml').read_text())
    if args.workers:config['workers']=args.workers
    import torch
    assert torch.cuda.is_available(),'No training without CUDA'
    assert json.loads((ROOT/'results/research_state.json').read_text())['gate_2_author_approved']
    tasks,manifest=prepare(config)
    print(json.dumps(manifest,ensure_ascii=False),flush=True)
    if args.prepare_only:return
    if args.job_limit:tasks=tasks[:args.job_limit]
    runstate=dict(status='running',pid=os.getpid(),started_at_utc=utc(),fingerprint=manifest['fingerprint'],
                  gpu=torch.cuda.get_device_name(0),workers=config['workers'],total_jobs=len(tasks),completed=0,failed=0)
    write_json(ROOT/'results/p3_job_state.json',runstate)
    with mp.get_context('spawn').Pool(config['workers'],initializer=init_worker) as pool:
        for state in pool.imap_unordered(model_job,tasks,chunksize=1):
            runstate['completed' if state['status']=='completed' else 'failed']+=1
            runstate.update(last_job={k:state[k] for k in ['scheme','source','seed','model','status']},updated_at_utc=utc())
            write_json(ROOT/'results/p3_job_state.json',runstate)
            print(json.dumps(runstate,ensure_ascii=False),flush=True)
    if runstate['failed']==0 and not args.job_limit:
        for plan_path in sorted((ROOT/'results/p3').glob('*/plan.json')):
            states=[json.loads((plan_path.parent/n/'state.json').read_text()) for n in config['models']]
            assert all(s['status']=='completed' and s['fingerprint']==manifest['fingerprint'] for s in states)
            selected=min(states,key=lambda s:s['best_cv_MSE'])['model']
            artifacts={}
            for n in config['models']:
                for f in ['predictions.parquet','best_oof.parquet','chosen_parameters.json']:
                    file=plan_path.parent/n/f
                    artifacts[f'{n}/{f}']=hashlib.sha256(file.read_bytes()).hexdigest()
            write_json(plan_path.parent/'bundle_frozen.json',dict(frozen_at_utc=utc(),fingerprint=manifest['fingerprint'],
                main_predictor=selected,selection_rule='inner_CV_only',artifact_sha256=artifacts,evaluation_labels_accessed=False))
    runstate.update(status='completed' if runstate['failed']==0 else 'completed_with_failures',finished_at_utc=utc())
    write_json(ROOT/'results/p3_job_state.json',runstate)
    if runstate['failed']:raise SystemExit('Failed jobs recorded; audit and resume required')


if __name__=='__main__':main()
