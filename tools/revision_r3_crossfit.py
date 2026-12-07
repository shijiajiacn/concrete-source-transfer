"""Five-fold source CV+ pilot with frozen XGBoost settings; no test-outcome tuning."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import src.models.gpu_regressors as gm
from src.models.supported_inputs import SupportedPreprocessor
gm.Preprocessor=SupportedPreprocessor
O=R/'results/revision_r3';x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False);y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
params=json.loads((R/'results/revision_r2/protocol.json').read_text())['xgb'];eligible=set(x.groupby('source_block').mix_id.nunique().loc[lambda v:v>=8].index)
assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),flush=True)
(O/'crossfit_protocol.json').write_text(json.dumps(dict(folds=5,parameters=params,sampling='Five random folds of eligible non-test sources. Noneligible sources may enter training. One 28-day residual per eligible source supplies source-subsampled CV+; record-pooled 28-day CV+ also evaluated.',training='Exclude test source, test-linked mixtures, each fold source and fold-linked mixtures. Training-only supported preprocessing.',claim='Empirical hierarchical adaptations of CV+; no transferred 95% finite-sample guarantee.',alpha=.05),indent=2))
for k,p in enumerate(sorted((R/'results/p3').glob('loso_*/plan.json'))):
 pl=json.loads(p.read_text())['plan'];source=pl['held_source'];seed=pl['seed'];T=x.loc[pl['test_record_ids']];rest=x[~x.source_block.eq(source)&~x.mix_id.isin(T.mix_id)];pool=sorted(eligible&set(rest.loc[rest.age_d.eq(28),'source_block']));rng=np.random.default_rng(seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16)+3300);folds=np.array_split(rng.permutation(pool),5);out=O/'crossfit'/p.parent.name;out.mkdir(parents=True,exist_ok=True)
 for fold,ss in enumerate(folds):
  dest=out/f'fold{fold}.parquet'
  if dest.exists():continue
  C=rest[rest.source_block.isin(ss)];F=rest[~rest.source_block.isin(ss)&~rest.mix_id.isin(C.mix_id)]
  assert set(F.source_block).isdisjoint(set(C.source_block)|set(T.source_block));assert set(F.mix_id).isdisjoint(set(C.mix_id)|set(T.mix_id))
  m=gm.GPURegressor('xgb',params,seed+fold).fit(F,y.loc[F.index].to_numpy());rows=[]
  for role,z in [('C',C),('T',T)]:
   q=z[['record_id','source_block','mix_id','age_d']].copy();q['mu']=m.predict(z)[0];q['y']=y.loc[z.index].to_numpy();q['role']=role;q['fold']=fold;rows.append(q)
  m.close();pd.concat(rows).to_parquet(dest,index=False);(out/f'fold{fold}_plan.json').write_text(json.dumps(dict(fit_ids=F.record_id.tolist(),cal_ids=C.record_id.tolist(),test_ids=T.record_id.tolist(),fold_sources=ss.tolist())))
 (out/'plan.json').write_text(json.dumps(dict(source=source,seed=seed,calibration_sources=pool)))
 if (k+1)%10==0:print(k+1,315,flush=True)
print('COMPLETED',flush=True)
