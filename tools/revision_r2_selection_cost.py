from pathlib import Path
import sys,json
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import src.models.gpu_regressors as gm
from src.models.supported_inputs import SupportedPreprocessor
gm.Preprocessor=SupportedPreprocessor
O=R/'results/revision_r2';x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False);y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
XP=json.loads((O/'protocol.json').read_text())['xgb'];rows=[]
for k,p in enumerate(sorted((R/'results/p3').glob('loso_*/plan.json'))):
 plan=json.loads(p.read_text())['plan'];s=plan['held_source'];seed=plan['seed'];ci=plan['calibration_record_ids'];ti=plan['test_record_ids'];T=x.loc[ti];T=T[T.age_d.eq(28)]
 pred=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');r=pred.loc[ci,'mu'].to_numpy()-y.loc[ci].to_numpy();mu=pred.loc[T.index,'mu'].to_numpy();yt=y.loc[T.index].to_numpy()
 for c in [30,40,50]:
  pv=(1+(r[:,None]>=mu[None,:]-c).sum(0))/(len(r)+1);sr=np.sort(pv);ok=np.flatnonzero(sr<=.05*np.arange(1,len(sr)+1)/len(sr));cut=sr[ok[-1]] if len(ok) else -np.inf;ac=pv<=cut;fail=ac&(yt<c)
  rows.append(dict(seed=seed,source=s,target=c,acceptance=ac.mean(),joint_failure=fail.mean(),fdp=fail.sum()/max(1,ac.sum()),accepted=int(ac.sum()),failed=int(fail.sum()),n=len(T)))
 # Matched point prediction: exclude 19 sources versus use all remaining sources.
 dest=O/'fixed_fit19'/p.parent.name/'xgb.parquet'
 if not dest.exists():
  dest.parent.mkdir(parents=True,exist_ok=True);F=x.loc[plan['fit_record_ids']];C=x.loc[ci];F=F[~F.mix_id.isin(C.mix_id)];test=x.loc[ti];assert torch.cuda.is_available();m=gm.GPURegressor('xgb',XP,seed).fit(F,y.loc[F.index].to_numpy());pr=m.predict(test)[0];m.close();pd.DataFrame(dict(record_id=ti,mu=pr,y=y.loc[ti].to_numpy(),source=s,seed=seed,nfit=len(F))).to_parquet(dest,index=False)
 if (k+1)%25==0:print(k+1,315,flush=True)
d=pd.DataFrame(rows);d.to_csv(O/'conformal_bh_by_source.csv',index=False);g=d.groupby('target')[['acceptance','joint_failure','fdp']].mean();g['conditional_failure']=g.joint_failure/g.acceptance;g.to_csv(O/'conformal_bh_summary.csv');print('COMPLETED',flush=True)
