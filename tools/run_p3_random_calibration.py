"""Additional ordinary random-calibration comparator with the same LOSO test sets."""
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib,json,multiprocessing as mp,os
from pathlib import Path
import sys,time,traceback

import numpy as np
import pandas as pd
import yaml

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
from run_p3 import write_json,write_frame,parameters,inner_folds,stable_int
from src.data.splits import SourcePlan,LabelAccess,make_source_plan
from src.models.gpu_regressors import GPURegressor,require_cuda


def init():
    global X
    import torch
    require_cuda();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    X=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False)


def run(task):
    plan,fp=task;out=R/'results/p3_randomcal'/f'loso_{plan.seed}_{stable_int(plan.held_source):08x}'
    out.mkdir(parents=True,exist_ok=True);state_path=out/'state.json'
    old=json.loads(state_path.read_text()) if state_path.exists() else {}
    if old:
        assert old['fingerprint']==fp
        if old['status']=='completed':return old
    state=dict(status='running',pid=os.getpid(),source=plan.held_source,seed=plan.seed,model='xgb_randomcal',
               scheme='randomcal_loso',fingerprint=fp,completed_trials=0,total_trials=20,started_at_utc=datetime.now(timezone.utc).isoformat())
    start=time.monotonic()
    try:
        write_json(out/'plan.json',asdict(plan));write_json(state_path,state)
        fit=X.loc[list(plan.fit_record_ids)].reset_index(drop=True)
        guard=LabelAccess(R/'data/processed/primary_labels.parquet',plan)
        y=guard.read('fit',fit.record_id)
        folds=inner_folds(fit,plan.seed)
        choices=parameters('xgb',plan.seed+stable_int(plan.held_source+'xgb'),20)
        best=None
        for j,p in enumerate(choices):
            f=out/f'trial_{j:02d}.json'
            if f.exists():result=json.loads(f.read_text())
            else:
                try:
                    pred=np.full(len(fit),np.nan)
                    for k,(tr,va) in enumerate(folds):
                        state.update(trial=j+1,fold=k+1,current_step='inner_CV');write_json(state_path,state)
                        m=GPURegressor('xgb',p,plan.seed+k).fit(fit.iloc[tr],y[tr]);pred[va]=m.predict(fit.iloc[va])[0];m.close()
                    errors=pd.DataFrame({'source':fit.source_block,'e':(pred-y)**2})
                    result=dict(trial=j,params=p,status='completed',source_balanced_MSE=float(errors.groupby('source').e.mean().mean()))
                except Exception as exc:result=dict(trial=j,params=p,status='failed',error=str(exc),traceback=traceback.format_exc())
                write_json(f,result)
            if result['status']=='completed' and (best is None or result['source_balanced_MSE']<best['source_balanced_MSE']):best=result
            state['completed_trials']=j+1;write_json(state_path,state)
        if best is None:raise RuntimeError('All ordinary-calibration trials failed')
        write_json(out/'chosen_parameters.json',best)
        ids=list(plan.fit_record_ids)+list(plan.calibration_record_ids)+list(plan.test_record_ids)
        m=GPURegressor('xgb',best['params'],plan.seed).fit(fit,y)
        prediction=X.loc[ids,['record_id','source_block','mix_id','age_d']].reset_index(drop=True)
        prediction['mu']=m.predict(X.loc[ids])[0];m.close()
        prediction['role']=['fit']*len(plan.fit_record_ids)+['calibration']*len(plan.calibration_record_ids)+['evaluation']*len(plan.test_record_ids)
        write_frame(out/'predictions.parquet',prediction)
        frozen={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['plan.json','chosen_parameters.json','predictions.parquet']}
        write_json(out/'bundle_frozen.json',dict(fingerprint=fp,artifact_sha256=frozen,evaluation_labels_accessed=False,frozen_at_utc=datetime.now(timezone.utc).isoformat()))
        state.update(status='completed',elapsed_this_invocation_seconds=time.monotonic()-start,evaluation_labels_accessed=False)
    except Exception as exc:state.update(status='failed',error=str(exc),traceback=traceback.format_exc())
    write_json(state_path,state);return state


def make_tasks(x,sizes,config,fp):
    tasks=[]
    for seed in config['seeds']:
        for source in sorted(sizes.loc[sizes.evaluation_eligible,'source_block']):
            original=make_source_plan(x,source,seed)
            rest=sorted(original.fit_record_ids+original.calibration_record_ids)
            rng=np.random.default_rng((seed+stable_int(source))%(2**32))
            perm=rng.permutation(rest).tolist();ncal=int(np.ceil(.2*len(perm)))
            cal,fit=perm[:ncal],perm[ncal:]
            plan=SourcePlan(source,seed,0,tuple(fit),tuple(cal),original.test_record_ids,
                tuple(sorted(x[x.record_id.isin(cal)].source_block.unique())),original.purged_record_ids,False)
            assert not set(x[x.record_id.isin(fit+cal)].mix_id)&set(x[x.record_id.isin(plan.test_record_ids)].mix_id)
            tasks.append((plan,fp))
    return tasks


def main():
    require_cuda();x=pd.read_parquet(R/'data/processed/primary_features.parquet')
    sizes=pd.read_csv(R/'results/p2_source_sizes.csv');config=yaml.safe_load((R/'configs/p3_benchmark.yaml').read_text())
    inputs=['tools/run_p3_random_calibration.py','src/models/gpu_regressors.py','src/data/splits.py',
            'tools/run_p3.py','prereg_P3_random_calibration_addendum.md','data/processed/primary_features.parquet',
            'data/processed/primary_labels.parquet']
    hashes={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in inputs}
    registration=json.loads((R/'results/p3_randomcal_registration.json').read_text())
    assert hashes['prereg_P3_random_calibration_addendum.md']==registration['sha256']
    fp=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    tasks=make_tasks(x,sizes,config,fp)
    write_json(R/'results/p3_randomcal_manifest.json',dict(fingerprint=fp,input_hashes=hashes,model_jobs=len(tasks),planned_inner_fits=len(tasks)*60))
    state=dict(status='running',pid=os.getpid(),total_jobs=len(tasks),completed=0,failed=0,fingerprint=fp)
    write_json(R/'results/p3_randomcal_job_state.json',state)
    with mp.get_context('spawn').Pool(2,initializer=init) as pool:
        for result in pool.imap_unordered(run,tasks):
            state['completed' if result['status']=='completed' else 'failed']+=1
            state['updated_at_utc']=datetime.now(timezone.utc).isoformat();write_json(R/'results/p3_randomcal_job_state.json',state)
            print(json.dumps(state),flush=True)
    state['status']='completed' if not state['failed'] else 'completed_with_failures'
    write_json(R/'results/p3_randomcal_job_state.json',state)
    if state['failed']:raise SystemExit('Random-calibration jobs failed; resume required')


if __name__=='__main__':main()
