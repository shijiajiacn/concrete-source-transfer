"""Fixed R2 analyses; preserve R1 and all primary artifacts. GPU fitting only."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import src.models.gpu_regressors as gm
from src.models.supported_inputs import SupportedPreprocessor
from src.conformal.lower_bounds import conformal_quantile
gm.Preprocessor=SupportedPreprocessor
O=R/'results/revision_r2';O.mkdir(exist_ok=True)
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False)
y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
sizes=x.groupby('source_block').mix_id.nunique();eligible=set(sizes[sizes>=8].index)
XP=dict(n_estimators=320,max_depth=4,learning_rate=.05,min_child_weight=3,reg_lambda=3,subsample=1.,colsample_bytree=1.)
CP=dict(iterations=200,depth=4,learning_rate=.05,l2_leaf_reg=3.)
assert torch.cuda.is_available()
protocol=dict(xgb=XP,cat=CP,ridge_alpha=1,hyperparameter_origin='Fixed researcher choices within existing grid ranges; XGB carried over unchanged from R1, not a selected trial or package default. Cat chosen before R2 outcomes, no tuning.',main='R1 fit partitions retained; A restricted to original calibration-eligible source pool; equal A/B record counts; four fixed predictors.',uci='Remove dataset:D1 from fit and both calibration pools, omit D1 test; repeat equal-size A/B XGB.',source_count='Nested 19 original, 29 and 39 excluded sources; one common XGB fit excluding all 39; pool/OPS/CDF/repeated thresholds on nested subsets.',training_cost='XGB fitted to every non-test source after purging test-linked mixtures; point prediction only, same fixed hyperparameters.',gpu=torch.cuda.get_device_name(0),status='specified_before_R2_outcomes')
(O/'protocol.json').write_text(json.dumps(protocol,indent=2))
paths=sorted((R/'results/p3').glob('loso_*/plan.json'))
def fitpredict(name,F,frames,seed):
 if name.startswith('ridge'):
  pre=SupportedPreprocessor().fit(F,y.loc[F.index].to_numpy());a=pre.transform(F);cols=np.arange(a.shape[1]) if name=='ridge_all' else np.array([8,10]);m=Ridge(alpha=1.).fit(a[:,cols],y.loc[F.index]);return [m.predict(pre.transform(v)[:,cols]) for v in frames]
 m=gm.GPURegressor(name,XP if name=='xgb' else CP,seed).fit(F,y.loc[F.index].to_numpy())
 out=[m.predict(v)[0] for v in frames];m.close();return out
def savejob(folder,F,groups,seed,source,models,extra):
 folder.mkdir(parents=True,exist_ok=True)
 for model in models:
  dest=folder/(model+'.parquet')
  if dest.exists():continue
  pred=fitpredict(model,F,list(groups.values()),seed);out=[]
  for (role,C),mu in zip(groups.items(),pred):
   q=C[['record_id','source_block','mix_id','age_d']].copy();q['y']=y.loc[C.index].to_numpy();q['mu']=mu;q['role']=role;out.append(q)
  pd.concat(out).to_parquet(dest,index=False)
 (folder/'plan.json').write_text(json.dumps(dict(seed=seed,source=source,fit_ids=F.record_id.tolist(),groups={k:v.record_id.tolist() for k,v in groups.items()},**extra),indent=2))
for k,p in enumerate(paths):
 plan=json.loads(p.read_text())['plan'];seed=plan['seed'];source=plan['held_source'];salt=int(hashlib.sha256(source.encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed+salt)
 fit=x.loc[plan['fit_record_ids']];B=x.loc[plan['calibration_record_ids']];T=x.loc[plan['test_record_ids']];fit=fit[~fit.mix_id.isin(B.mix_id)]
 held=set()
 for _,g in fit.groupby('source_block'):
  ids=sorted(g.mix_id.unique());n=len(ids)
  if n>=2:held.update(rng.choice(ids,size=min(n-1,max(1,int(np.ceil(.2*n)))),replace=False))
 Aall=fit[fit.mix_id.isin(held)];F=fit[~fit.mix_id.isin(held)]
 rest=x[~x.source_block.eq(source)&~x.mix_id.isin(T.mix_id)];pool=eligible&set(rest.loc[rest.age_d.eq(28),'source_block'])
 A=Aall[Aall.source_block.isin(pool&set(F.source_block))]
 def equalize(A,B,seedoffset):
  rg=np.random.default_rng(seed+salt+seedoffset);n=min(len(A),len(B));assert n>=19
  return A.iloc[rg.choice(len(A),n,replace=False)],B.iloc[rg.choice(len(B),n,replace=False)]
 Aeq,Beq=equalize(A,B,2000)
 assert set(Aeq.source_block)<=pool and set(Beq.source_block)<=pool
 assert set(F.mix_id).isdisjoint(set(Aeq.mix_id)|set(Beq.mix_id)|set(T.mix_id))
 extra=dict(A_pool_source_count=A.source_block.nunique(),B_pool_source_count=B.source_block.nunique(),A_source_sizes=[int(sizes[s]) for s in Aeq.source_block.unique()],B_source_sizes=[int(sizes[s]) for s in Beq.source_block.unique()])
 savejob(O/'controlled'/p.parent.name,F,{'A':Aeq,'B':Beq,'T':T},seed,source,['xgb','cat','ridge_all','ridge_age_wb'],extra)
 if source!='dataset:D1':
  Fu=F[~F.source_block.eq('dataset:D1')];Au=A[~A.source_block.eq('dataset:D1')];Bu=B[~B.source_block.eq('dataset:D1')];Au,Bu=equalize(Au,Bu,2000)
  savejob(O/'no_uci'/p.parent.name,Fu,{'A':Au,'B':Bu,'T':T},seed,source,['xgb'],{})
 # All 39 sources absent from the common fit, nested calibration sets chosen feature-only.
 extras=sorted(pool-set(plan['calibration_sources'])-{source});rg=np.random.default_rng(seed+salt+3000);extras=rg.choice(extras,20,replace=False).tolist();cs=list(plan['calibration_sources'])+extras
 C=rest[rest.source_block.isin(cs)];F39=rest[~rest.source_block.isin(cs)&~rest.mix_id.isin(C.mix_id)]
 savejob(O/'source_counts'/p.parent.name,F39,{'C':C,'T':T},seed,source,['xgb'],dict(nested_calibration_sources=cs))
 savejob(O/'all_fit'/p.parent.name,rest,{'T':T},seed,source,['xgb'],{})
 # Add both fixed ridge baselines to the original source-held fit population.
 F0=x.loc[plan['fit_record_ids']]
 savejob(O/'ridge_benchmark'/p.parent.name,F0,{'T':T},seed,source,['ridge_all','ridge_age_wb'],{})
 print(k+1,len(paths),source,flush=True)
print('COMPLETED',flush=True)
