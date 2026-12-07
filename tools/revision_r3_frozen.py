from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.conformal.lower_bounds import conformal_quantile as cq
O=R/'results/revision_r3';x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
rows=[];bounds=[]
def summarize(df,stem):
 rng=np.random.default_rng(20261123);out=[]
 for (method,calage,target),g in df.groupby(['method','calage','target']):
  v=g.groupby('source')[['coverage','margin','acceptance','joint_failure','joint_noncoverage','mse']].mean();idx=rng.integers(len(v),size=(10000,len(v)));a=v.acceptance.to_numpy();f=v.joint_failure.to_numpy();bs_a=a[idx].mean(1);bs_f=f[idx].mean(1);ratio=bs_f[bs_a>0]/bs_a[bs_a>0];cov=v.coverage.to_numpy();lo,hi=np.quantile(cov[idx].mean(1),[.025,.975]);out.append(dict(method=method,calage=calage,target=target,coverage=cov.mean(),cov_lo=lo,cov_hi=hi,margin=v.margin.mean(),rmse=np.sqrt(v.mse.mean()),acceptance=a.mean(),failure=f.mean()/a.mean() if a.mean() else np.nan,accepted_noncoverage=v.joint_noncoverage.mean()/a.mean() if a.mean() else np.nan,fail_lo=np.quantile(ratio,.025) if len(ratio) else np.nan,fail_hi=np.quantile(ratio,.975) if len(ratio) else np.nan,accepted_sources=int((a>0).sum()),accepted_events=int(g.accepted.sum()),failed_events=int(g.failed.sum())))
 pd.DataFrame(out).to_csv(O/(stem+'_summary.csv'),index=False);df.to_csv(O/(stem+'_by_source.csv'),index=False)
def evaluate(seed,source,method,calage,T,mu,L):
 yy=T.y.to_numpy();acov=yy>=L
 for c in [30,40,50]:
  ac=L>=c;bad=ac&(yy<c);nc=ac&~acov;assert np.all(~bad|nc)
  rows.append(dict(seed=seed,source=source,method=method,calage=calage,target=c,coverage=acov.mean(),margin=np.mean(mu-L),mse=np.mean((mu-yy)**2),acceptance=ac.mean(),joint_failure=bad.mean(),joint_noncoverage=nc.mean(),accepted=int(ac.sum()),failed=int(bad.sum())))
 q=pd.DataFrame(dict(record_id=T.index,y=yy,mu=mu,lower=L));q['seed']=seed;q['source']=source;q['method']=method;q['calage']=calage;bounds.append(q)
if __name__=='__main__':
 for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
  pl=json.loads(p.read_text())['plan'];seed=pl['seed'];source=pl['held_source'];ci=pl['calibration_record_ids'];ti=[i for i in pl['test_record_ids'] if x.loc[i,'age_d']==28];T=x.loc[ti].copy();T['y']=y.loc[ti];xp=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');lp=pd.read_parquet(p.parent/'lgbm/predictions.parquet').set_index('record_id');mu=xp.loc[ti,'mu'].to_numpy()
  for calage in ['all ages','28 days']:
   cc=ci if calage=='all ages' else [i for i in ci if x.loc[i,'age_d']==28];r=xp.loc[cc,'mu'].to_numpy()-y.loc[cc].to_numpy();rng=np.random.default_rng(seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16)+3301);groups=x.loc[cc,'source_block'].to_numpy();pick=[rng.choice(np.flatnonzero(groups==s)) for s in sorted(set(groups))];assert len(pick)==19
   for method,L,center in [('Pooled XGB',mu-cq(r),mu),('OPS XGB',mu-cq(r[pick]),mu),('Relative-score XGB',mu-cq(r/np.maximum(xp.loc[cc,'mu'].to_numpy(),10))*np.maximum(mu,10),mu),('CQR',lp.loc[ti,'q05'].to_numpy()-cq(lp.loc[cc,'q05'].to_numpy()-y.loc[cc].to_numpy()),lp.loc[ti,'mu'].to_numpy())]:evaluate(seed,source,method,calage,T,center,L)
 summarize(pd.DataFrame(rows),'age_scale');pd.concat(bounds).to_parquet(O/'age_scale_bounds.parquet',index=False)
 # Fixed common average-margin interpolation. No extrapolation or test-selected optimum.
 z=pd.read_csv(R/'results/revision_r2/controlled_curves_by_source.csv').query('experiment=="controlled" and model=="xgb"');print(z.columns.tolist(),flush=True)
 z=z.groupby(['source','origin','alpha'])[['coverage','margin']].mean();sources=sorted(z.index.get_level_values('source').unique());aa=sorted(z.index.get_level_values('alpha').unique());arr={o:np.stack([z.xs((s,o),level=('source','origin')).reindex(aa).to_numpy() for s in sources]) for o in ['within','excluded']};rng=np.random.default_rng(20261124);idx=rng.integers(len(sources),size=(10000,len(sources)));out=[]
 def interp(v,m):
  order=np.argsort(v[:,1]);v=v[order];return np.interp(m,v[:,1],v[:,0]) if v[:,1].min()<=m<=v[:,1].max() else np.nan
 for margin in [10.,12.,15.]:
  av={o:interp(v.mean(0),margin) for o,v in arr.items()};dif=[]
  for ids in idx:
   d=interp(arr['excluded'][ids].mean(0),margin)-interp(arr['within'][ids].mean(0),margin)
   if np.isfinite(d):dif.append(d)
  out.append(dict(margin=margin,represented_coverage=av['within'],excluded_coverage=av['excluded'],difference_pp=100*(av['excluded']-av['within']),lo=100*np.quantile(dif,.025) if dif else np.nan,hi=100*np.quantile(dif,.975) if dif else np.nan,valid_bootstraps=len(dif)))
 pd.DataFrame(out).to_csv(O/'equal_average_margin.csv',index=False)
 # Original marked operating points: same accepted-set conditioning for failure and noncoverage.
 orig=pd.read_parquet(R/'results/revision_r2/screening28_record_bounds.parquet').query('age==28');out=[]
 for (seed,source,method),v in orig.groupby(['seed','source','method']):
  for c in [30,40,50]:
   a=v.lower>=c;f=a&(v.y<c);n=a&(v.y<v.lower);assert (~f|n).all();out.append(dict(seed=seed,source=source,method=method,target=c,a=a.mean(),f=f.mean(),n=n.mean()))
 z=pd.DataFrame(out).groupby(['method','target','source'])[['a','f','n']].mean().groupby(['method','target']).mean();z['failure']=z.f/z.a;z['accepted_noncoverage']=z.n/z.a;z.to_csv(O/'accepted_conditioning.csv');print('COMPLETED',flush=True)
