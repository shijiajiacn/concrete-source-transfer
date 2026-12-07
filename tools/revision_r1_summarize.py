from pathlib import Path
import numpy as np,pandas as pd,json,sys
from scipy.stats import binomtest,spearmanr
R=Path(__file__).resolve().parents[1];O=R/'results/revision_r1';sys.path.insert(0,str(R))
from src.conformal.lower_bounds import weighted_quantile
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
# Literature-motivated equal-source CDF pooling without an infinity correction:
# asymptotic comparator, explicitly distinct from the reviewer's infinity-atom version.
extras=[];erows=[];ab=[]
for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
 plan=json.loads(p.read_text())['plan'];pr=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');ci=plan['calibration_record_ids'];ti=plan['test_record_ids'];groups=x.loc[ci,'source_block'];w=1/groups.map(groups.value_counts()).to_numpy();r=pr.loc[ci,'mu'].to_numpy()-y.loc[ci].to_numpy();mu=pr.loc[ti,'mu'].to_numpy();yt=y.loc[ti].to_numpy();order=np.argsort(r);cw=np.cumsum(w[order]);seed=plan['seed'];source=plan['held_source']
 for a in [.05,.1,.2]:
  q=r[order[np.searchsorted(cw,(1-a)*w.sum())]];ab.append(dict(seed=seed,source=source,method='xgb_CDF_pool',alpha=a,coverage=float((yt>=mu-q).mean()),margin=float(q)))
  if a==.05:
   L=mu-q;erows.append(pd.DataFrame(dict(seed=seed,source=source,method='xgb_CDF_pool',record_id=ti,y=yt,lower=L,specimen=x.loc[ti,'specimen'].to_numpy())))
   for c in [30,40,50]:
    ac=L>=c;fa=ac&(yt<c);extras.append(dict(seed=seed,source=source,method='xgb_CDF_pool',target=c,n=len(yt),acceptance=ac.mean(),joint_failure=fa.mean(),accepted=int(ac.sum()),failed=int(fa.sum()),infinite=0.))
pd.DataFrame(ab).to_csv(O/'cdf_pool.csv',index=False)
bounds=pd.concat([pd.read_parquet(O/'record_bounds.parquet'),*erows],ignore_index=True);bounds.to_parquet(O/'record_bounds_all.parquet',index=False)
a=pd.concat([pd.read_csv(O/'alpha_curves.csv'),pd.DataFrame(ab)]);a.groupby(['method','alpha'])[['coverage','margin']].mean().to_csv(O/'alpha_summary.csv')
s=pd.concat([pd.read_csv(O/'screening.csv'),pd.DataFrame(extras)]);s.to_csv(O/'screening_all.csv',index=False)
rows=[];rng=np.random.default_rng(20261120)
for (method,c),g in s.groupby(['method','target']):
 z=g.groupby('source')[['acceptance','joint_failure','infinite']].mean();A=z.acceptance.to_numpy();F=z.joint_failure.to_numpy();idx=rng.integers(len(z),size=(10000,len(z)));ba=A[idx].mean(1);bf=F[idx].mean(1);valid=ba>0;ratio=bf[valid]/ba[valid]
 rows.append(dict(method=method,target=c,acceptance=A.mean(),joint_failure=F.mean(),conditional_failure=F.mean()/A.mean() if A.mean()>0 else np.nan,accept_lo=np.quantile(ba,.025),accept_hi=np.quantile(ba,.975),failure_lo=np.quantile(ratio,.025) if len(ratio) else np.nan,failure_hi=np.quantile(ratio,.975) if len(ratio) else np.nan,bootstrap_zero_acceptance=int((~valid).sum()),infinite=z.infinite.mean(),accepted_sources=int((A>0).sum()),accepted_events=int(g.accepted.sum()),failure_events=int(g.failed.sum())))
pd.DataFrame(rows).to_csv(O/'screening_summary.csv',index=False)
# Geometry restriction changes evaluation only; fitted predictors unchanged.
bounds['covered']=bounds.y>=bounds.lower
geo=bounds[bounds.specimen.eq('cylinder_equivalent_published')].groupby(['method','source']).covered.mean().groupby('method').agg(['mean','count']);geo.to_csv(O/'geometry_evaluation_sensitivity.csv')
# Paired source bootstrap on new controlled fits; do not use seeds as independent sources.
c=pd.read_csv(O/'controlled.csv');assert len(c)==315
z=c.groupby('source').mean(numeric_only=True)
def pair(v):
 v=np.asarray(v);idx=np.random.default_rng(20261120).integers(len(v),size=(10000,len(v)));nz=v[v!=0]
 return dict(mean=float(v.mean()),median=float(np.median(v)),ci95=np.quantile(v[idx].mean(1),[.025,.975]).tolist(),positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum()),sign_p=float(binomtest(int((nz>0).sum()),len(nz),.5).pvalue) if len(nz) else 1.)
res={'coverage_difference_pp':pair(100*(z.excluded_coverage-z.within_coverage)),'margin_difference':pair(z.excluded_margin-z.within_margin),'within_coverage':float(z.within_coverage.mean()),'excluded_coverage':float(z.excluded_coverage.mean()),'within_margin':float(z.within_margin.mean()),'excluded_margin':float(z.excluded_margin.mean()),'nfit_range':[int(c.nfit.min()),int(c.nfit.max())],'ncal_range':[int(c.ncal.min()),int(c.ncal.max())],'ridge_all_rmse':float(z.ridge_all_mse.mean()**.5),'ridge_age_wb_rmse':float(z.ridge_age_wb_mse.mean()**.5),'xgb_rmse':float((c.rmse**2).mean()**.5)}
(O/'controlled_summary.json').write_text(json.dumps(res,indent=2))
d=pd.read_csv(O/'residual_decomposition.csv');d=d[d.model.eq('xgb')].groupby('source').mean(numeric_only=True)
cor={k:dict(rho=float(spearmanr(d.mse,d[k]).statistic),p=float(spearmanr(d.mse,d[k]).pvalue)) for k in ['n','shift_distance']};(O/'error_correlations.json').write_text(json.dumps(cor,indent=2))
print(json.dumps(res,indent=2));print(a.groupby(['method','alpha'])[['coverage','margin']].mean().to_string());print(geo.to_string())
