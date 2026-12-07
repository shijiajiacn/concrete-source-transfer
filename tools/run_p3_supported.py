"""Repeat only the two affected model families on the original frozen grid."""
from datetime import datetime,timezone
import hashlib,json,multiprocessing as mp,os
from pathlib import Path
import sys,time,traceback
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
from run_p3 import write_json,write_frame,inner_folds
from src.data.splits import SourcePlan,LabelAccess
from src.models.supported_inputs import SupportedGPURegressor,require_cuda


def init():
    global X
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1);require_cuda()
    X=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False)


def run(task):
    key,entry,name,fp=task;p=SourcePlan(**entry['plan']);root=R/'results/p3_supported'/key/name
    root.mkdir(parents=True,exist_ok=True);sp=root/'state.json'
    old=json.loads(sp.read_text()) if sp.exists() else {}
    if old:
        assert old['fingerprint']==fp
        if old['status']=='completed':return old
    state=dict(status='running',pid=os.getpid(),scheme=entry['scheme'],source=p.held_source,seed=p.seed,
               model=name,fingerprint=fp,completed_trials=0,total_trials=20,started_at_utc=datetime.now(timezone.utc).isoformat())
    start=time.monotonic()
    try:
        fit=X.loc[list(p.fit_record_ids)].reset_index(drop=True)
        y=LabelAccess(R/'data/processed/primary_labels.parquet',p).read('fit',fit.record_id)
        choices=json.loads((R/'results/p3'/key/name/'search_space_draws.json').read_text())
        assert len(choices)==20
        folds=inner_folds(fit,p.seed);best=None
        for j,params in enumerate(choices):
            trial_path=root/f'trial_{j:02d}.json'
            if trial_path.exists():res=json.loads(trial_path.read_text())
            else:
                pred=np.full(len(fit),np.nan);sd=pred.copy();t=time.monotonic();recoveries=[]
                try:
                    for k,(tr,va) in enumerate(folds):
                        state.update(current_step='inner_CV',trial=j+1,fold=k+1);write_json(sp,state)
                        m=SupportedGPURegressor(name,params,p.seed+k).fit(fit.iloc[tr],y[tr])
                        pred[va],sd[va]=m.predict(fit.iloc[va]);recoveries.extend(m.recoveries);m.close()
                    err=pd.DataFrame({'source':fit.source_block,'e':(pred-y)**2})
                    res=dict(status='completed',trial=j,params=params,source_balanced_MSE=float(err.groupby('source').e.mean().mean()),
                             seconds=time.monotonic()-t,numerical_recoveries=recoveries)
                    if best is None or res['source_balanced_MSE']<best['source_balanced_MSE']:
                        oof=fit[['record_id','source_block','mix_id']].copy()
                        oof['mu']=pred;oof['sd']=sd;oof['fit_strength_mpa']=y;write_frame(root/'best_oof.parquet',oof)
                except Exception as exc:res=dict(status='failed',trial=j,params=params,error=str(exc),traceback=traceback.format_exc())
                write_json(trial_path,res)
            if res['status']=='completed' and (best is None or res['source_balanced_MSE']<best['source_balanced_MSE']):best=res
            state['completed_trials']=j+1;write_json(sp,state)
        if best is None:raise RuntimeError('All supported-input CV trials failed')
        write_json(root/'chosen_parameters.json',dict(params=best['params'],inner_source_balanced_MSE=best['source_balanced_MSE'],
             selection_rule='corrected inner-source CV only',test_labels_read=False))
        state['current_step']='final_fit';write_json(sp,state)
        m=SupportedGPURegressor(name,best['params'],p.seed).fit(fit,y)
        ids=list(p.fit_record_ids)+list(p.calibration_record_ids)+list(p.test_record_ids)
        frame=X.loc[ids];mu,sd=m.predict(frame)
        pred=frame[['record_id','source_block','mix_id','age_d']].reset_index(drop=True)
        pred['role']=['fit']*len(p.fit_record_ids)+['calibration']*len(p.calibration_record_ids)+['evaluation']*len(p.test_record_ids)
        pred['mu']=mu;pred['sd']=sd;write_frame(root/'predictions.parquet',pred)
        write_json(root/'support_projection.json',dict(inactive_indices=np.flatnonzero(~m.pre.active).tolist(),
             numerical_recoveries=m.recoveries,posterior_precision='float64' if name=='gp' else 'float32'))
        m.close();state.update(status='completed',current_step='predictions_frozen_no_test_labels_read',best_cv_MSE=best['source_balanced_MSE'],
            elapsed_this_invocation_seconds=time.monotonic()-start,finished_at_utc=datetime.now(timezone.utc).isoformat(),evaluation_labels_accessed=False)
    except Exception as exc:state.update(status='failed',error=str(exc),traceback=traceback.format_exc())
    write_json(sp,state);return state


def main():
    require_cuda();manifest=json.loads((R/'results/p3_manifest.json').read_text())
    files=['src/models/supported_inputs.py','tools/run_p3_supported.py','prereg_P3_supported_inputs_addendum.md',
           'src/models/gpu_regressors.py','src/models/gp_precision_recovery.py']
    hashes={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in files}
    fp=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    tasks=[];paths=sorted((R/'results/p3').glob('*/plan.json'));assert len(paths)==325
    for path in paths:
        entry=json.loads(path.read_text())
        for model in ['gp','deep_ens']:tasks.append((path.parent.name,entry,model,fp))
    write_json(R/'results/p3_supported_manifest.json',dict(fingerprint=fp,input_hashes=hashes,model_jobs=650,planned_inner_fits=39000,
         original_fingerprint=manifest['fingerprint'],original_plans_unchanged=True,parameter_draws_unchanged=True))
    state=dict(status='running',pid=os.getpid(),total_jobs=650,completed=0,failed=0,fingerprint=fp)
    write_json(R/'results/p3_supported_job_state.json',state)
    with mp.get_context('spawn').Pool(2,initializer=init) as pool:
        for s in pool.imap_unordered(run,tasks):
            state['completed' if s['status']=='completed' else 'failed']+=1
            state['updated_at_utc']=datetime.now(timezone.utc).isoformat();write_json(R/'results/p3_supported_job_state.json',state)
            print(json.dumps(state),flush=True)
    state['status']='completed' if not state['failed'] else 'completed_with_failures';write_json(R/'results/p3_supported_job_state.json',state)
    if state['failed']:raise SystemExit('Supported-input jobs failed; inspect and resume')
    # Recompute model choice from corrected CV, retaining immutable tree artifacts.
    for path in paths:
        dirs={n:(R/'results/p3_supported'/path.parent.name/n if n in ['gp','deep_ens'] else path.parent/n)
              for n in manifest['config']['models']}
        choices={n:json.loads((d/'chosen_parameters.json').read_text())['inner_source_balanced_MSE'] for n,d in dirs.items()}
        frozen={}
        for name,d in dirs.items():
            for file in ['predictions.parquet','best_oof.parquet','chosen_parameters.json']:
                f=d/file;frozen[str(f.relative_to(R))]=hashlib.sha256(f.read_bytes()).hexdigest()
        write_json(R/'results/p3_supported'/path.parent.name/'bundle_frozen.json',dict(fingerprint=fp,
             main_predictor=min(choices,key=choices.get),model_directories={n:str(d.relative_to(R)) for n,d in dirs.items()},
             artifact_sha256=frozen,frozen_at_utc=datetime.now(timezone.utc).isoformat(),test_labels_accessed=False))


if __name__=='__main__':main()
