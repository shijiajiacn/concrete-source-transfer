"""Post-review fixed-fit equal-calibration-size experiment; no test-dependent tuning."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.models.gpu_regressors import GPURegressor
from src.conformal.lower_bounds import conformal_quantile
from sklearn.linear_model import Ridge
from src.models.supported_inputs import SupportedPreprocessor
O=R/'results/revision_r1';O.mkdir(exist_ok=True)
assert torch.cuda.is_available()
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False)
y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
params=dict(n_estimators=320,max_depth=4,learning_rate=.05,min_child_weight=3,reg_lambda=3,subsample=1.,colsample_bytree=1.)
(O/'controlled_protocol.json').write_text(json.dumps(dict(status='fixed_before_new_outcomes',parameters=params,seeds=[20261104,20261105,20261106,20261107,20261108],calibration='A:20% of mixture groups per fit source with >=2 groups, B:excluded-source rows; equal subsampled row counts',purging='test groups already removed; B groups purged from fit pool; A groups removed globally',tuning='none; fixed XGBoost settings; held-source outcomes excluded from fitting'),indent=2))
paths=sorted((R/'results/p3').glob('loso_*/plan.json'))
for k,p in enumerate(paths):
 dest=O/'controlled'/f'{p.parent.name}.json';dest.parent.mkdir(exist_ok=True)
 if dest.exists():continue
 plan=json.loads(p.read_text())['plan'];seed=plan['seed'];source=plan['held_source'];rng=np.random.default_rng(seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16))
 fit=x.loc[plan['fit_record_ids']];B=x.loc[plan['calibration_record_ids']];T=x.loc[plan['test_record_ids']]
 fit=fit[~fit.mix_id.isin(B.mix_id)]
 held=set()
 for _,g in fit.groupby('source_block'):
  ids=sorted(g.mix_id.unique());n=len(ids)
  if n>=2:held.update(rng.choice(ids,size=min(n-1,max(1,int(np.ceil(.2*n)))),replace=False))
 A=fit[fit.mix_id.isin(held)];F=fit[~fit.mix_id.isin(held)]
 A=A[A.source_block.isin(F.source_block)]
 n=min(len(A),len(B));assert n>=19
 A=A.iloc[rng.choice(len(A),n,replace=False)];B=B.iloc[rng.choice(len(B),n,replace=False)]
 assert set(F.mix_id).isdisjoint(set(A.mix_id)|set(B.mix_id)|set(T.mix_id))
 assert set(F.source_block).isdisjoint(set(B.source_block)|set(T.source_block))
 assert set(A.source_block)<=set(F.source_block)
 model=GPURegressor('xgb',params,seed).fit(F,y.loc[F.index].to_numpy());mu=model.predict(T)[0]
 row=dict(seed=seed,source=source,nfit=len(F),ncal=n,nA_sources=A.source_block.nunique(),nB_sources=B.source_block.nunique(),ntest=len(T),rmse=float(np.mean((mu-y.loc[T.index])**2)**.5))
 for label,C in [('within',A),('excluded',B)]:
  q=conformal_quantile(model.predict(C)[0]-y.loc[C.index].to_numpy());row[label+'_margin']=q;row[label+'_coverage']=float(np.mean(y.loc[T.index].to_numpy()>=mu-q))
 model.close()
 # Simple fixed ridge baselines, evaluated on the same reduced fit/test population.
 pre=SupportedPreprocessor().fit(F,y.loc[F.index].to_numpy());tr,te=pre.transform(F),pre.transform(T)
 for label,cols in [('ridge_all',np.arange(tr.shape[1])),('ridge_age_wb',np.array([8,10]))]:
  m=Ridge(alpha=1.).fit(tr[:,cols],y.loc[F.index]);pr=m.predict(te[:,cols]);row[label+'_mse']=float(np.mean((pr-y.loc[T.index])**2))
 dest.write_text(json.dumps(row,indent=2));print(k+1,len(paths),source,flush=True)
pd.DataFrame([json.loads(p.read_text()) for p in sorted((O/'controlled').glob('*.json'))]).to_csv(O/'controlled.csv',index=False)
print('COMPLETED',flush=True)
