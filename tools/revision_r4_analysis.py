from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));from src.conformal.lower_bounds import conformal_quantile as cq
O=R/'results/revision_r4';x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
rows=[];record=[]
def evaluate(v,seed,source,method,design):
 yy=v.y.to_numpy();L=v.lower.to_numpy();mu=(v.own_mu if 'own_mu' in v else v.mu).to_numpy();mask=v.age.eq(28).to_numpy()
 for c in [30,40,50]:
  yt=yy[mask];lt=L[mask];a=lt>=c;f=a&(yt<c);n=a&(yt<lt);assert np.all(~f|n)
  rows.append(dict(seed=seed,source=source,method=method,design=design,target=c,coverage=np.mean(yy>=L),margin=np.mean(mu-L),mse=np.mean((mu-yy)**2),acceptance=a.mean(),joint_failure=f.mean(),joint_noncoverage=n.mean(),accepted=int(a.sum()),failed=int(f.sum()),noncovered=int(n.sum())))
 q=v.copy();q['seed']=seed;q['source']=source;q['method']=method;q['design']=design;record.append(q)
# Original marked bounds for conditional source-balanced uncertainty.
v=pd.read_parquet(R/'results/revision_r2/screening28_record_bounds.parquet')
for (seed,source,method),g in v.groupby(['seed','source','method']):evaluate(g,seed,source,method,'Primary all-age calibration')
for p in sorted((R/'results/revision_r2/controlled').glob('*/plan.json')):
 pl=json.loads(p.read_text());d=pd.read_parquet(p.parent/'xgb.parquet');T=d[d.role=='T'].rename(columns={'age_d':'age'}).copy()
 for role,method in [('A','Represented'),('B','Excluded')]:
  C=d[d.role==role];q=cq((C.mu-C.y).to_numpy());T['lower']=T.mu-q;evaluate(T,pl['seed'],pl['source'],method,'Controlled calibration origin')
# Gaussian plug-in uses calibration outcomes ONLY, not any held-test RMSE.
for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
 pl=json.loads(p.read_text())['plan'];d=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');ti=pl['test_record_ids'];T=pd.DataFrame({'record_id':ti,'mu':d.loc[ti,'mu'].to_numpy(),'y':y.loc[ti].to_numpy(),'age':x.loc[ti,'age_d'].to_numpy()})
 for age in ['all ages','28 days']:
  ci=pl['calibration_record_ids'];ci=ci if age=='all ages' else [i for i in ci if x.loc[i,'age_d']==28];res=d.loc[ci,'mu']-y.loc[ci];ss=x.loc[ci,'source_block'];mse=(res**2).groupby(ss).mean().mean();q=norm.ppf(.95)*np.sqrt(mse);T['lower']=T.mu-q;evaluate(T,pl['seed'],pl['held_source'],'Gaussian RMSE','Gaussian / '+age)
pd.DataFrame(rows).to_csv(O/'operating_by_source.csv',index=False);pd.concat(record).to_parquet(O/'record_bounds.parquet',index=False)
rng=np.random.default_rng(20261126);out=[]
for (design,method,target),g in pd.DataFrame(rows).groupby(['design','method','target']):
 v=g.groupby('source')[['coverage','margin','mse','acceptance','joint_failure','joint_noncoverage']].mean();ids=rng.integers(len(v),size=(10000,len(v)));a=v.acceptance.to_numpy();f=v.joint_failure.to_numpy();n=v.joint_noncoverage.to_numpy();ba=a[ids].mean(1);good=ba>0;bf=f[ids].mean(1)[good]/ba[good];bn=n[ids].mean(1)[good]/ba[good];cov=v.coverage.to_numpy();out.append(dict(design=design,method=method,target=target,coverage=cov.mean(),cov_lo=np.quantile(cov[ids].mean(1),.025),cov_hi=np.quantile(cov[ids].mean(1),.975),margin=v.margin.mean(),rmse=np.sqrt(v.mse.mean()),acceptance=a.mean(),accept_lo=np.quantile(ba,.025),accept_hi=np.quantile(ba,.975),failure=f.mean()/a.mean() if a.mean() else np.nan,fail_lo=np.quantile(bf,.025) if len(bf) else np.nan,fail_hi=np.quantile(bf,.975) if len(bf) else np.nan,noncoverage=n.mean()/a.mean() if a.mean() else np.nan,noncov_lo=np.quantile(bn,.025) if len(bn) else np.nan,noncov_hi=np.quantile(bn,.975) if len(bn) else np.nan,accepting_sources=int((a>0).sum()),accepted_events=int(g.accepted.sum())))
pd.DataFrame(out).to_csv(O/'operating_summary.csv',index=False)
# Paired origin changes, including ratio statistics evaluated within each bootstrap.
z=pd.DataFrame(rows).query('design=="Controlled calibration origin"');out=[]
for c in [30,40,50]:
 v=z[z.target==c].groupby(['source','method'])[['acceptance','joint_failure']].mean().unstack();a=v.acceptance;f=v.joint_failure;ids=rng.integers(len(v),size=(10000,len(v)))
 for metric in ['acceptance','failure']:
  av=a.Represented.to_numpy();bv=a.Excluded.to_numpy()
  if metric=='failure':ab=av[ids].mean(1);bb=bv[ids].mean(1);valid=(ab>0)&(bb>0);d=f.Excluded.to_numpy()[ids].mean(1)[valid]/bb[valid]-f.Represented.to_numpy()[ids].mean(1)[valid]/ab[valid];mean=f.Excluded.mean()/bv.mean()-f.Represented.mean()/av.mean()
  else:d=(bv-av)[ids].mean(1);mean=(bv-av).mean()
  out.append(dict(target=c,metric=metric,difference_pp=100*mean,lo=100*np.quantile(d,.025),hi=100*np.quantile(d,.975)))
pd.DataFrame(out).to_csv(O/'controlled_screening_paired.csv',index=False)
print('COMPLETED',flush=True)
