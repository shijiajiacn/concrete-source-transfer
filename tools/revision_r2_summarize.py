from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd
from scipy.stats import binomtest
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.conformal.lower_bounds import conformal_quantile
O=R/'results/revision_r2';alphas=sorted(set(np.round(np.arange(.01,.301,.01),5).tolist()+[.025,.075]))
def pair(v):
 v=np.asarray(v,float);idx=np.random.default_rng(20261121).integers(len(v),size=(10000,len(v)));nz=v[v!=0]
 return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),lo=float(np.quantile(v[idx].mean(1),.025)),hi=float(np.quantile(v[idx].mean(1),.975)),positive=int((v>0).sum()),ties=int((v==0).sum()),negative=int((v<0).sum()),sign_p=float(binomtest((nz>0).sum(),len(nz),.5).pvalue) if len(nz) else 1.)
rows=[];partitions=[];budget=[];points=[]
for folder in ['controlled','no_uci']:
 files=sorted((O/folder).glob('*/plan.json'));assert len(files)==(315 if folder=='controlled' else 310),(folder,len(files))
 for p in files:
  pl=json.loads(p.read_text());seed=pl['seed'];source=pl['source']
  for f in sorted(p.parent.glob('*.parquet')):
   d=pd.read_parquet(f);T=d[d.role=='T'];mu=T.mu.to_numpy();yt=T.y.to_numpy();M=(T.age_d==28).to_numpy();a=d[d.role=='A'];b=d[d.role=='B'];mse=np.mean((mu-yt)**2)
   if f.stem=='xgb':partitions.append(dict(experiment=folder,seed=seed,source=source,nfit=len(pl['fit_ids']),ncal=len(a),A_sources=a.source_block.nunique(),B_sources=b.source_block.nunique(),A_pool=pl.get('A_pool_source_count'),B_pool=pl.get('B_pool_source_count'),A_source_size_median=np.median(pl.get('A_source_sizes',[np.nan])),B_source_size_median=np.median(pl.get('B_source_sizes',[np.nan]))))
   for origin,C in [('within',a),('excluded',b)]:
    r=(C.mu-C.y).to_numpy()
    for alpha in alphas:
     q=conformal_quantile(r,alpha);L=mu-q
     rows.append(dict(experiment=folder,seed=seed,source=source,model=f.stem,origin=origin,alpha=alpha,coverage=np.mean(yt>=L),margin=q,mse=mse))
     if folder=='controlled' and f.stem=='xgb' and alpha==.05:
      for c in [30,40,50]:
       ac=L[M]>=c;fail=ac&(yt[M]<c);points.append(dict(seed=seed,source=source,origin=origin,target=c,acceptance=ac.mean(),joint_failure=fail.mean()))
# Common fitted predictor, nested calibration source counts.
for p in sorted((O/'source_counts').glob('*/plan.json')):
 pl=json.loads(p.read_text());seed=pl['seed'];source=pl['source'];d=pd.read_parquet(p.parent/'xgb.parquet');T=d[d.role=='T'];mu=T.mu.to_numpy();yt=T.y.to_numpy();rng=np.random.default_rng(seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16)+201)
 for S in [19,29,39]:
  ss=pl['nested_calibration_sources'][:S];C=d[(d.role=='C')&d.source_block.isin(ss)];r=(C.mu-C.y).to_numpy();g=C.source_block.to_numpy();picks=np.column_stack([rng.choice(np.flatnonzero(g==s),200,replace=True) for s in ss]);sample=r[picks];w=np.array([1/(g==s).sum() for s in g]);ix=np.argsort(r);cw=np.cumsum(w[ix]);rank=int(np.ceil((S+1)*.95-1e-12));qs=np.sort(sample,axis=1)[:,rank-1]
  stats={'Pooled':conformal_quantile(r),'CDF pooling':r[ix[np.searchsorted(cw,.95*w.sum())]],'Mean-threshold OPS':qs.mean()}
  # Corrected mean-p merger: finite at S>=39; threshold max sampled score at S=39.
  stats['Doubled-mean-p OPS']=np.inf if .025*(S+1)<1-1e-12 else sample.max()
  for name,q in stats.items():budget.append(dict(seed=seed,source=source,S=S,rank=rank,method=name,coverage=np.mean(yt>=mu-q),margin=q,draw_sd=0))
  budget.append(dict(seed=seed,source=source,S=S,rank=rank,method='OPS (200-draw mean)',coverage=np.mean([(yt>=mu-q).mean() for q in qs]),margin=qs.mean(),draw_sd=qs.std(ddof=1)))
c=pd.DataFrame(rows);c.to_csv(O/'controlled_curves_by_source.csv',index=False);c.groupby(['experiment','model','origin','alpha'])[['coverage','margin','mse']].mean().to_csv(O/'controlled_curves.csv');pd.DataFrame(partitions).to_csv(O/'controlled_partitions.csv',index=False)
results={};p=c[c.alpha==.05].groupby(['experiment','model','source','origin'])[['coverage','margin','mse']].mean().unstack()
for (exp,model),g in p.groupby(level=[0,1]):
 z=g.droplevel([0,1]);results[exp+'_'+model]={'coverage':pair(100*(z.coverage.excluded-z.coverage.within)),'margin':pair(z.margin.excluded-z.margin.within),'within':float(z.coverage.within.mean()),'excluded':float(z.coverage.excluded.mean()),'within_margin':float(z.margin.within.mean()),'excluded_margin':float(z.margin.excluded.mean()),'rmse':float(np.sqrt(z.mse.within.mean())),'ceiling_ties':int(((z.coverage.within==1)&(z.coverage.excluded==1)).sum())}
# UCI removal effect compares exactly the same remaining 62 evaluation sources.
for origin in ['within','excluded']:
 a=c.query('experiment=="controlled" and model=="xgb" and alpha==.05').groupby(['source','origin'])[['coverage','margin']].mean().xs(origin,level='origin');b=c.query('experiment=="no_uci" and model=="xgb" and alpha==.05').groupby(['source','origin'])[['coverage','margin']].mean().xs(origin,level='origin');results['uci_effect_'+origin]={'coverage_pp':pair(100*(b.coverage-a.loc[b.index].coverage)),'margin':pair(b.margin-a.loc[b.index].margin)}
pd.DataFrame(budget).to_csv(O/'source_count_by_source.csv',index=False);bg=pd.DataFrame(budget);bg.groupby(['S','rank','method'])[['coverage','margin','draw_sd']].mean().to_csv(O/'source_count_summary.csv')
pd.DataFrame(points).to_csv(O/'controlled_screening28.csv',index=False);z=pd.DataFrame(points).groupby(['origin','target'])[['acceptance','joint_failure']].mean();z['conditional_failure']=z.joint_failure/z.acceptance;z.to_csv(O/'controlled_screening28_summary.csv')
# Main-regression benchmark baselines (same primary split populations).
rr=[]
for p in sorted((O/'ridge_benchmark').glob('*/plan.json')):
 pl=json.loads(p.read_text())
 for name in ['ridge_all','ridge_age_wb']:
  v=pd.read_parquet(p.parent/(name+'.parquet'));r=v.mu-v.y;den=np.sum((v.y-v.y.mean())**2);rr.append(dict(seed=pl['seed'],source=pl['source'],model=name,n=len(v),mse=(r*r).mean(),mae=np.abs(r).mean(),r2=1-np.sum(r*r)/den if den>0 else np.nan))
r=pd.DataFrame(rr);r.to_csv(O/'ridge_benchmark_by_source.csv',index=False);rr=[]
for (model,seed),v in r.groupby(['model','seed']):rr.append(dict(model=model,seed=seed,source_rmse=np.sqrt(v.mse.mean()),source_mae=v.mae.mean(),source_r2=v.r2.mean(),row_rmse=np.sqrt(np.average(v.mse,weights=v.n))))
pd.DataFrame(rr).to_csv(O/'ridge_benchmark_by_seed.csv',index=False)
# Cost of reserving 19 sources: same fixed configuration and test data, no A reservation.
cost=[]
for p in sorted((O/'fixed_fit19').glob('*/xgb.parquet')):
 a=pd.read_parquet(p);b=pd.read_parquet(O/'all_fit'/p.parent.name/'xgb.parquet');pl=json.loads((O/'all_fit'/p.parent.name/'plan.json').read_text());assert list(a.record_id)==list(b.record_id)
 cost.append(dict(seed=pl['seed'],source=pl['source'],with_cal_mse=np.mean((a.mu-a.y)**2),all_fit_mse=np.mean((b.mu-b.y)**2),nfit19=int(a.nfit.iloc[0]),nfit_all=len(pl['fit_ids'])))
assert len(cost)==315;z=pd.DataFrame(cost);z.to_csv(O/'calibration_training_cost.csv',index=False);g=z.groupby('source').mean(numeric_only=True);results['training_cost']={'with_cal_rmse':float(np.sqrt(g.with_cal_mse.mean())),'all_fit_rmse':float(np.sqrt(g.all_fit_mse.mean())),'mse_difference':pair(g.with_cal_mse-g.all_fit_mse)}
# Scope of source sizes, extrema and noise corrections.
z=pd.DataFrame(partitions).query('experiment=="controlled"');results['partitions']=z.drop(columns=['source','experiment']).describe().to_dict()
d=pd.read_csv(O/'decomposition_summary.csv').set_index('model').loc['xgb'];results['error_fractions']={k:float(d[k]/d.mse) for k in ['bias2','bias2_iid','bias2_cluster']}
rep=pd.read_csv(O/'ops_paired_redraws.csv').groupby('repeat').difference.mean();results['redraw_comparison']={'positive_repeats':int((rep>0).sum()),'total':len(rep),'difference_pp_quantiles':(100*rep.quantile([.025,.5,.975])).to_dict()}
(O/'summary.json').write_text(json.dumps(results,indent=2));print(json.dumps({k:v for k,v in results.items() if k!='partitions'},indent=2));print('COMPLETED')
