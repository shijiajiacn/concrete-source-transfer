"""Recover GP final-fit NotPSD errors without changing any search choice."""
from datetime import datetime,timezone
import fcntl,hashlib,json,os
from pathlib import Path
import sys,time

import pandas as pd
import torch

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));sys.path.insert(0,str(R/'tools'))
from run_p3 import write_json,write_frame
from src.data.splits import SourcePlan,LabelAccess
from src.models.gpu_regressors import require_cuda
from src.models.gp_precision_recovery import DoublePrecisionGP


def main():
    lock=(R/'logs/p3_gp_recovery.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require_cuda();torch.set_num_threads(2)
    assert not (R/'results/p3_evaluation_authorisation.json').exists(),'Do not alter fits after test evaluation'
    manifest=json.loads((R/'results/p3_manifest.json').read_text())
    for name,digest in manifest['input_hashes'].items():
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,name
    reg=json.loads((R/'results/p3_numerical_recovery_registration.json').read_text())
    assert hashlib.sha256((R/reg['document']).read_bytes()).hexdigest()==reg['sha256']
    x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False)
    recovered=[]
    for file in sorted((R/'results/p3').glob('*/gp/state.json')):
        old=json.loads(file.read_text())
        if old.get('status')!='failed':continue
        if old.get('current_step')!='final_fit' or 'Matrix not positive definite' not in old.get('error',''):
            print(f'Unhandled failure retained: {file}',flush=True);continue
        out=file.parent;archive=out/'numerical_recovery';archive.mkdir(exist_ok=True)
        if not (archive/'initial_state.json').exists():write_json(archive/'initial_state.json',old)
        trials=[json.loads(p.read_text()) for p in sorted(out.glob('trial_*.json'))]
        assert len(trials)==20
        best=min((t for t in trials if t['status']=='completed'),key=lambda t:t['source_balanced_MSE'])
        choice=json.loads((out/'chosen_parameters.json').read_text());assert best['params']==choice['params']
        plan=SourcePlan(**json.loads((out.parent/'plan.json').read_text())['plan'])
        hashes={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(out.glob('trial_*.json'))+[out/'best_oof.parquet',out/'chosen_parameters.json']}
        write_json(archive/'original_artifact_sha256.json',hashes)
        print(f'Recover float64 GP {old["source"]} seed={old["seed"]}',flush=True)
        fit=x.loc[list(plan.fit_record_ids)]
        y=LabelAccess(R/'data/processed/primary_labels.parquet',plan).read('fit',fit.record_id)
        start=time.monotonic()
        model=DoublePrecisionGP('gp',choice['params'],plan.seed).fit(fit,y)
        ids=list(plan.fit_record_ids)+list(plan.calibration_record_ids)+list(plan.test_record_ids)
        frame=x.loc[ids];mu,sd=model.predict(frame);model.close()
        pred=frame[['record_id','source_block','mix_id','age_d']].reset_index(drop=True)
        pred['role']=['fit']*len(plan.fit_record_ids)+['calibration']*len(plan.calibration_record_ids)+['evaluation']*len(plan.test_record_ids)
        pred['mu']=mu;pred['sd']=sd
        record=dict(recovered_at_utc=datetime.now(timezone.utc).isoformat(),precision='torch.float64',device='cuda:0',
            reason='original final-fit float32 NotPSDError',hyperparameters_changed=False,evaluation_labels_read=False,
            calibration_labels_read=False,elapsed_seconds=time.monotonic()-start,
            code_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in
                ['tools/recover_p3_gp.py','src/models/gp_precision_recovery.py','prereg_P3_numerical_recovery_addendum.md']})
        write_json(archive/'recovery.json',record)
        choice['numerical_recovery']=record;write_json(out/'chosen_parameters.json',choice)
        write_frame(out/'predictions.parquet',pred)
        state={k:v for k,v in old.items() if k not in ['error','traceback']}
        state.update(status='completed',current_step='predictions_frozen_no_test_labels_read',pid=os.getpid(),
            finished_at_utc=record['recovered_at_utc'],updated_at_utc=record['recovered_at_utc'],
            elapsed_this_invocation_seconds=record['elapsed_seconds'],successful_trials=sum(t['status']=='completed' for t in trials),
            fits_this_invocation=1,evaluation_labels_accessed=False,numerical_recovery=record)
        write_json(file,state);recovered.append(str(file.relative_to(R)))
        print('Recovered: '+str(file),flush=True)
    write_json(R/'results/p3_numerical_recovery_latest.json',dict(recovered=recovered,finished_at_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
