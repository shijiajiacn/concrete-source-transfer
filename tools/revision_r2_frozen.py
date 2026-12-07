"""R2 analyses using frozen primary predictions. No model fitting or outcome-based tuning."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'tools')]
from src.conformal.lower_bounds import conformal_quantile
import evaluate_p3 as e
O=R/'results/revision_r2';x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False);y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
choices={(v['seed'],v['source']):v for v in json.loads((R/'results/p3_calibration_choices.json').read_text()) if v['scheme']=='loso'}
bounds=pd.read_parquet(R/'results/revision_r1/record_bounds_all.parquet');bounds['age']=bounds.record_id.map(x.age_d)
alphas=sorted(set(np.round(np.arange(.01,.501,.01),5).tolist()+[.025,.075]))
curves=[];points=[];cond=[];decomp=[];extra=[];meanreps=[];repcompare=[]
def decision(seed,source,method,a,c,L,yt,mask):
 L=L[mask];yy=yt[mask];ac=L>=c;bad=ac&(yy<c)
 return dict(seed=seed,source=source,method=method,alpha=a,target=c,n=len(yy),acceptance=ac.mean(),joint_failure=bad.mean(),accepted=int(ac.sum()),failed=int(bad.sum()),base_failure=float((yy<c).mean()))
for k,p in enumerate(sorted((R/'results/p3_supported').glob('loso_*/bundle_frozen.json'))):
 b=json.loads(p.read_text());plan=json.loads((R/'results/p3'/p.parent.name/'plan.json').read_text())['plan'];seed=plan['seed'];source=plan['held_source'];ci=plan['calibration_record_ids'];ti=plan['test_record_ids'];yc=y.loc[ci].to_numpy();yt=y.loc[ti].to_numpy();age=x.loc[ti].age_d.to_numpy();mask=age==28;assert mask.any()
 xp=pd.read_parquet(R/b['model_directories']['xgb']/'predictions.parquet').set_index('record_id');lp=pd.read_parquet(R/b['model_directories']['lgbm']/'predictions.parquet').set_index('record_id');mu=xp.loc[ti,'mu'].to_numpy();lm=lp.loc[ti,'mu'].to_numpy();lq=lp.loc[ti,'q05'].to_numpy();r=xp.loc[ci,'mu'].to_numpy()-yc;cr=lp.loc[ci,'q05'].to_numpy()-yc
 rr=R/'results/p3_randomcal'/p.parent.name;rp=pd.read_parquet(rr/'predictions.parquet').set_index('record_id');ri=json.loads((rr/'plan.json').read_text())['calibration_record_ids'];randr=rp.loc[ri,'mu'].to_numpy()-y.loc[ri].to_numpy();randmu=rp.loc[ti,'mu'].to_numpy()
 groups=x.loc[ci].source_block.to_numpy();ss=sorted(set(groups));rng=np.random.default_rng(seed+e.stable_int(source)+20261120);pick=np.column_stack([rng.choice(np.flatnonzero(groups==s),size=200,replace=True) for s in ss]);samples=r[pick];selected=choices[(seed,source)]['selected_calibration_record_ids'];ops=xp.loc[selected,'mu'].to_numpy()-y.loc[selected].to_numpy()
 w=np.array([1/(groups==g).sum() for g in groups]);order=np.argsort(r);cw=np.cumsum(w[order]);qs=samples.max(1)
 # Mean thresholds: heuristic, NOT Dunn's p-value merging guarantee.
 Lmean=mu-qs.mean();meanreps.append(dict(seed=seed,source=source,coverage=(yt>=Lmean).mean(),margin=qs.mean()))
 pooledcov=(yt>=mu-conformal_quantile(r)).mean()
 for j,q in enumerate(qs):repcompare.append(dict(seed=seed,source=source,repeat=j,difference=(yt>=mu-q).mean()-pooledcov))
 # One-sided double-mean-p merger (Dunn-style guarantee uses factor 2): at S=19 p>=.05, doubled>=.10; 95% bound is unbounded.
 for a in alphas:
  j=int(np.ceil((len(ss)+1)*(1-a)-1e-12));qops=conformal_quantile(ops,a);qmean=np.sort(samples,axis=1)[:,j-1].mean() if j<=len(ss) else np.inf
  qcdf=r[order[min(np.searchsorted(cw,(1-a)*w.sum()),len(r)-1)]]
  methods={'Random CP-XGB':randmu-conformal_quantile(randr,a),'Pooled CP-XGB':mu-conformal_quantile(r,a),'OPS CP-XGB':mu-qops,'CDF pooling':mu-qcdf,'CQR':lq-conformal_quantile(cr,a),'Mean-threshold OPS':mu-qmean}
  for method,L in methods.items():
   for c in [30,40,50]:curves.append(decision(seed,source,method,a,c,L,yt,mask))
   if a==.05:
    for c in [30,40,50]:points.append(decision(seed,source,method,a,c,L,yt,mask))
    for axis,bins,values in [('prediction',[-np.inf,30,40,50,60,np.inf],mu),('age',[-np.inf,7,27.9999,28,90,np.inf],age)]:
     bi=np.digitize(values,bins,right=True)-1
     for ix in range(len(bins)-1):
      take=bi==ix
      if take.any():cond.append(dict(seed=seed,source=source,method=method,axis=axis,bin=ix,n=int(take.sum()),coverage=(yt[take]>=L[take]).mean(),margin=(mu[take]-L[take]).mean(),own_margin=((lm if method=='CQR' else randmu if method=='Random CP-XGB' else mu)[take]-L[take]).mean()))
    extra.append(pd.DataFrame(dict(seed=seed,source=source,record_id=ti,method=method,y=yt,mu=mu,own_mu=lm if method=='CQR' else randmu if method=='Random CP-XGB' else mu,lower=L,age=age)))
 for name,pr in [('Point XGB',mu),('Point random-XGB',randmu),('Point LGBM',lm)]:
  for c in [30,40,50]:points.append(decision(seed,source,name,0,c,pr,yt,mask))
 # Source error components, iid and mixture-cluster corrections for mean-residual noise.
 for name,d in b['model_directories'].items():
  pred=pd.read_parquet(R/d/'predictions.parquet').set_index('record_id').loc[ti,'mu'].to_numpy();res=pred-yt;n=len(res);mix=x.loc[ti,'mix_id'].to_numpy();M=len(set(mix));var=res.var(ddof=1);v_iid=var/n
  cluster=pd.Series(res-res.mean()).groupby(mix).sum();v_cluster=(M/(M-1))*np.square(cluster).sum()/n**2 if M>1 else np.nan
  decomp.append(dict(seed=seed,source=source,model=name,n=n,mixes=M,bias2=res.mean()**2,within_var=res.var(),mse=np.mean(res**2),iid_mean_variance=v_iid,cluster_mean_variance=v_cluster,bias2_iid=res.mean()**2-v_iid,bias2_cluster=res.mean()**2-v_cluster))
 if (k+1)%25==0:print(k+1,315,flush=True)
for name,rows in [('risk_curves_by_source',curves),('screening28_by_source',points),('conditional_by_source',cond),('decomposition_corrected',decomp),('mean_threshold_ops',meanreps),('ops_paired_redraws',repcompare)]:pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
pd.concat(extra).to_parquet(O/'screening28_record_bounds.parquet',index=False)
# Summary curves retain every fixed alpha, no operating-level selection for deployment.
c=pd.DataFrame(curves).groupby(['method','alpha','target'])[['acceptance','joint_failure','base_failure']].mean();c['conditional_failure']=c.joint_failure/c.acceptance;c.to_csv(O/'risk_curves.csv')
rng=np.random.default_rng(20261121);rows=[]
for (method,target),g in pd.DataFrame(points).groupby(['method','target']):
 v=g.groupby('source')[['acceptance','joint_failure','base_failure']].mean();idx=rng.integers(len(v),size=(10000,len(v)));a=v.acceptance.to_numpy();f=v.joint_failure.to_numpy();ba=a[idx].mean(1);bf=f[idx].mean(1);ok=ba>0;rat=bf[ok]/ba[ok]
 rows.append(dict(method=method,target=target,acceptance=a.mean(),conditional_failure=f.mean()/a.mean() if a.mean()>0 else np.nan,accept_lo=np.quantile(ba,.025),accept_hi=np.quantile(ba,.975),failure_lo=np.quantile(rat,.025) if len(rat) else np.nan,failure_hi=np.quantile(rat,.975) if len(rat) else np.nan,base_failure=v.base_failure.mean(),accepted_sources=int((a>0).sum()),accepted_events=int(g.accepted.sum()),failed_events=int(g.failed.sum()),sources=len(v),records=int(g[g.seed==g.seed.iloc[0]].n.sum())))
pd.DataFrame(rows).to_csv(O/'screening28_summary.csv',index=False)
cc=pd.DataFrame(cond).groupby(['method','axis','bin','source'])[['coverage','margin','own_margin']].mean();out=cc.groupby(['method','axis','bin']).mean();out['sources']=cc.groupby(['method','axis','bin']).size();out.to_csv(O/'conditional_summary.csv')
c=c.reset_index();rr=[]
for (m,t),v in c.groupby(['method','target']):
 ok=v[(v.conditional_failure<=.05)&(v.acceptance>0)]
 if len(ok):z=ok.loc[ok.acceptance.idxmax()];rr.append(dict(method=m,target=t,alpha=z.alpha,acceptance=z.acceptance,failure=z.conditional_failure))
 else:rr.append(dict(method=m,target=t,alpha=np.nan,acceptance=0,failure=np.nan))
pd.DataFrame(rr).to_csv(O/'empirical_risk_envelope.csv',index=False)
z=pd.DataFrame(decomp);z.groupby('model').mean(numeric_only=True).to_csv(O/'decomposition_summary.csv')
cov=pd.read_csv(R/'results/p3_coverage_by_source.csv').query('scheme=="loso"').groupby(['method','source']).coverage.mean();rows=[]
for method,v in cov.groupby(level=0):rows.append(dict(method=method,exact_zero=int((v==0).sum()),exact_one=int((v==1).sum()),below90=int((v<.9).sum()),sources=len(v)))
pd.DataFrame(rows).to_csv(O/'coverage_extremes.csv',index=False)
print('COMPLETED',flush=True)
