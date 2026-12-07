"""Complete long-run postprocessing after the training tmux session exits.

The supervisor never edits searches, retries on favourable outcomes, or reads
strength values. It waits for the original session, then finishes missing stages.
"""
from datetime import datetime,timezone
import json,os
from pathlib import Path
import subprocess,sys,time

R=Path(__file__).resolve().parents[1];SOCKET=str(R/'logs/jobs.sock')


def read(p):
    try:return json.loads((R/p).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}


def session_exists():
    # '=' forces an exact session match: the supervisor shares this prefix.
    return subprocess.run(['tmux','-S',SOCKET,'has-session','-t','=concrete-p3'],capture_output=True).returncode==0


def worker_exists(state):
    try:
        cmd=Path(f'/proc/{state["pid"]}/cmdline').read_text()
        return 'run_p3.py' in cmd or 'run_p3_random_calibration.py' in cmd
    except (FileNotFoundError,PermissionError,KeyError):return False


def save(status,**details):
    d=dict(status=status,pid=os.getpid(),updated_at_utc=datetime.now(timezone.utc).isoformat(),**details)
    p=R/'results/p3_supervisor_state.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
    print(json.dumps(d,ensure_ascii=False),flush=True)


def main():
    save('waiting_for_training_and_original_pipeline')
    while session_exists() or worker_exists(read('results/p3_job_state.json')) or worker_exists(read('results/p3_randomcal_job_state.json')):
        time.sleep(30)
    core=read('results/p3_job_state.json')
    if core.get('status')!='completed':
        manifest=read('results/p3_manifest.json')
        states=list((R/'results/p3').glob('*/*/state.json'))
        if len(states)!=manifest.get('model_jobs'):
            save('needs_attention',reason='Training stopped with unattempted tasks; saved trials remain resumable')
            return 1
        save('checking_registered_GP_numerical_recovery')
        with (R/'logs/p3_gp_recovery.log').open('a') as log:
            recovered=subprocess.run([sys.executable,str(R/'tools/recover_p3_gp.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT)
        if recovered.returncode or any(json.loads(p.read_text()).get('status')!='completed' for p in states):
            save('needs_attention',reason='Some fixed tasks remain incomplete after the registered numerical recovery')
            return 1
        # The original live parent still counts earlier failures. Replaying the
        # immutable runner skips completed checkpoints and freezes all bundles.
        save('reconciling_completed_checkpoints_and_freezing_bundles')
        with (R/'logs/p3_reconciliation.log').open('a') as log:
            checked=subprocess.run([sys.executable,str(R/'tools/run_p3.py')],cwd=R,stdout=log,stderr=subprocess.STDOUT)
        if checked.returncode:
            save('needs_attention',reason='Checkpoint reconciliation failed; see p3_reconciliation.log')
            return checked.returncode
        core=read('results/p3_job_state.json')
    summary=read('results/p3_summary.json')
    report=R/'reports/gate_3.md'
    if summary.get('status')=='completed' and summary.get('fingerprint')==core.get('fingerprint') and report.exists():
        save('completed',postprocessing='already finished by original pipeline')
    else:
        save('finishing_missing_postprocessing')
        with (R/'logs/p3_finish.log').open('a') as f:
            result=subprocess.run(['bash',str(R/'tools/finish_p3.sh')],cwd=R,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            save('needs_attention',reason='Postprocessing failed; see logs/p3_finish.log',returncode=result.returncode)
            return result.returncode
        save('completed',postprocessing='finished by supervisor')
    subprocess.run([sys.executable,str(R/'tools/p3_progress.py')],cwd=R,check=True)
    subprocess.run(['tmux','-S',SOCKET,'kill-session','-t','concrete-progress'],capture_output=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
