"""Post-review analyses of frozen predictions. Preserve every original artifact."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from scipy.stats import binomtest,spearmanr
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'tools')]
import evaluate_p3 as e
from src.models.supported_inputs import SupportedPreprocessor
from src.data.splits import SourcePlan
from src.conformal.lower_bounds import conformal_quantile,weighted_quantile
O=R/'results/revision_r1';O.mkdir(exist_ok=True);e.Preprocessor=SupportedPreprocessor
x=pd.read_parquet(R/'data/processed/primary_features.parquet');xi=x.set_index('record_id',drop=False)
y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
files=['data/processed/primary_features.parquet','data/processed/primary_labels.parquet','results/p3_coverage_by_source.csv','results/p3_predictive_by_source.csv']
hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files}
source_cov=pd.read_csv(R/'results/p3_coverage_by_source.csv');source_cov=source_cov[source_cov.scheme.eq('loso')]
def paired(v):
 v=np.asarray(v,float);rng=np.random.default_rng(20261120);boots=v[rng.integers(len(v),size=(10000,len(v)))].mean(1);nz=v[v!=0]
 return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),ci95=np.quantile(boots,[.025,.975]).tolist(),positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum()),sign_p=float(binomtest(int((nz>0).sum()),len(nz),.5).pvalue) if len(nz) else 1.)
cm=source_cov.groupby(['source','method'])[['coverage','mean_margin']].mean().unstack()
summary={'paired_coverage_pp':paired(100*(cm.coverage.xgb_hcp_k0-cm.coverage.xgb_pooled_source_cal)),'paired_margin_mpa':paired(cm.mean_margin.xgb_hcp_k0-cm.mean_margin.xgb_pooled_source_cal)}
tails=[]
for method,g in source_cov.groupby('method'):
 z=g.groupby('source').coverage.mean();seed=g.groupby('seed').coverage.mean()
 tails.append(dict(method=method,q05=z.quantile(.05),q10=z.quantile(.1),median=z.median(),fraction_ge90=(z>=.9).mean(),seed_sd=seed.std(),coverage=z.mean(),without_UCI_evaluation=z.drop('dataset:D1').mean()))
pd.DataFrame(tails).to_csv(O/'coverage_tails.csv',index=False)
# Feature and observed strength descriptions, preserving original scales.
desc=[]
from src.models.gpu_regressors import FEATURES
for c in FEATURES+['strength_mpa']:
 v=y if c=='strength_mpa' else x[c]
 desc.append(dict(variable=c,n=v.notna().sum(),missing_fraction=v.isna().mean(),min=v.min(),mean=v.mean(),median=v.median(),max=v.max()))
pd.DataFrame(desc).to_csv(O/'descriptives.csv',index=False)
x.groupby('dataset_id').size().rename('records').to_csv(O/'dataset_counts.csv')
x.groupby(['specimen','strength_scale'],dropna=False).size().rename('records').to_csv(O/'specimen_counts.csv')
sizes=pd.read_csv(R/'results/p2_source_sizes.csv');summary['source_eligibility']=dict(total=136,evaluation=63,age28_eligible=int((sizes.evaluation_eligible & sizes.age28_unique_mixes.ge(1)).sum()),age28_records=int(x.age_d.eq(28).sum()),age28_fraction=float(x.age_d.eq(28).mean()))
repeats=[];alphas=[];decisions=[];decomp=[];weights=[];plans=[];record_bounds=[]
choices=json.loads((R/'results/p3_calibration_choices.json').read_text());choices={(r['seed'],r['source']):r for r in choices if r['scheme']=='loso'}
for k,p in enumerate(sorted((R/'results/p3_supported').glob('loso_*/bundle_frozen.json'))):
 b=json.loads(p.read_text());plan=SourcePlan(**json.loads((R/'results/p3'/p.parent.name/'plan.json').read_text())['plan']);source=plan.held_source;seed=plan.seed
 bundle={n:pd.read_parquet(R/d/'predictions.parquet') for n,d in b['model_directories'].items()}
 calids=list(plan.calibration_record_ids);testids=list(plan.test_record_ids);fit=xi.loc[list(plan.fit_record_ids)];cal=xi.loc[calids];test=xi.loc[testids];yt=y.loc[testids].to_numpy();yc=y.loc[calids].to_numpy()
 lower,_,_=e.bounds(bundle,b['main_predictor'],x,plan)
 xp=bundle['xgb'].set_index('record_id');mu=xp.loc[testids,'mu'].to_numpy();r=xp.loc[calids,'mu'].to_numpy()-yc
 pp=R/'results/p3_randomcal'/p.parent.name;rp=pd.read_parquet(pp/'predictions.parquet').set_index('record_id');rpplan=json.loads((pp/'plan.json').read_text());ids=rpplan['calibration_record_ids'];lower['split_cp_random']=rp.loc[testids,'mu'].to_numpy()-conformal_quantile(rp.loc[ids,'mu'].to_numpy()-y.loc[ids].to_numpy())
 groups=cal.source_block.to_numpy();uniq=sorted(set(groups));S=len(uniq);w=np.array([1/np.sum(groups==s) for s in groups]);assert S==19
 # All calibration sources get mass 1/(S+1), test mass 1/(S+1).
 balanced=weighted_quantile(r,w,np.array([1.]),alpha=.05)[0]
 # Avoid boundary roundoff: at 19 sources and 95%, the exact threshold is the max.
 balanced=float(r.max())
 lower['xgb_equal_source_pooled']=mu-balanced
 old=source_cov[(source_cov.seed==seed)&source_cov.source.eq(source)]
 for method,L in lower.items():
  record_bounds.append(pd.DataFrame(dict(seed=seed,source=source,method=method,record_id=testids,y=yt,lower=L,specimen=test.specimen.to_numpy())))
  cov=float(np.mean(yt>=L))
  if method!='xgb_equal_source_pooled':assert np.isclose(cov,old.set_index('method').loc[method,'coverage'])
  for c in [30,40,50]:
   accept=L>=c;fail=accept&(yt<c)
   decisions.append(dict(seed=seed,source=source,method=method,target=c,n=len(yt),acceptance=accept.mean(),joint_failure=fail.mean(),accepted=int(accept.sum()),failed=int(fail.sum()),infinite=float(np.isneginf(L).mean())))
 # Repeated independent one-residual-per-source draws, fixed predictors.
 rng=np.random.default_rng(seed+e.stable_int(source)+20261120);pick=np.column_stack([rng.choice(np.flatnonzero(groups==s),size=200,replace=True) for s in uniq]);qs=r[pick].max(1)
 for j,q in enumerate(qs):repeats.append(dict(seed=seed,source=source,repeat=j,coverage=float((yt>=mu-q).mean()),margin=float(q),calibration_records=len(r),fraction_used=S/len(r)))
 chosen=choices[(seed,source)]['selected_calibration_record_ids'];indices=cal.index.get_indexer(chosen)
 quant=bundle['lgbm'].set_index('record_id');qcr=quant.loc[calids,'q05'].to_numpy()-yc
 for a in [.05,.1,.2]:
  for name,qq in [('xgb_pooled',conformal_quantile(r,a)),('xgb_OPS',conformal_quantile(r[indices],a)),('xgb_equal_source_pooled',float(r.max()) if a==.05 else weighted_quantile(r,w,np.array([1.]),a)[0])]:
   alphas.append(dict(seed=seed,source=source,method=name,alpha=a,coverage=float((yt>=mu-qq).mean()),margin=qq))
  q=conformal_quantile(qcr,a);L=quant.loc[testids,'q05'].to_numpy()-q
  alphas.append(dict(seed=seed,source=source,method='CQR_fixed_q05',alpha=a,coverage=float((yt>=L).mean()),margin=float((quant.loc[testids,'mu'].to_numpy()-L).mean())))
 cw,tw=e.approximate_weights(fit,cal,test)
 weights.append(dict(source=source,seed=seed,ncal=len(cw),ess=float(cw.sum()**2/(cw**2).sum()),min=float(cw.min()),median=float(np.median(cw)),max=float(cw.max()),cal_sum=float(cw.sum()),test_median=float(np.median(tw)),test_max=float(tw.max()),infinite_by_mass=float((tw>cw.sum()/19).mean()),infinite_observed=float(np.isneginf(lower['weighted_cp_approx']).mean())))
 pre=SupportedPreprocessor().fit(fit,y.loc[fit.index].to_numpy());distance=float(np.linalg.norm(pre.transform(test).mean(0)-pre.transform(fit).mean(0)))
 for name,pred in bundle.items():
  rr=pred.set_index('record_id').loc[testids,'mu'].to_numpy()-yt
  decomp.append(dict(seed=seed,source=source,model=name,n=len(rr),bias=float(rr.mean()),bias2=float(rr.mean()**2),within_var=float(rr.var()),mse=float(np.mean(rr**2)),shift_distance=distance))
 plans.append(dict(source=source,seed=seed,nfit=len(fit),ncal=len(cal),ntest=len(test),cal_sources=S))
 if (k+1)%25==0:print(k+1,315,flush=True)
for name,data in [('ops_repeats',repeats),('alpha_curves',alphas),('screening',decisions),('residual_decomposition',decomp),('weight_diagnostics',weights),('partition_sizes',plans)]:pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
pd.concat(record_bounds,ignore_index=True).to_parquet(O/'record_bounds.parquet',index=False)
rep=pd.DataFrame(repeats);rep_summary=rep.groupby('repeat')[['coverage','margin']].mean();summary['OPS_repeated']=dict(coverage=rep_summary.coverage.describe(percentiles=[.025,.5,.975]).to_dict(),margin=rep_summary.margin.describe(percentiles=[.025,.5,.975]).to_dict(),fraction_used_min=float(rep.fraction_used.min()),fraction_used_max=float(rep.fraction_used.max()))
a=pd.DataFrame(alphas);summary['equal_source_95']=a[(a.method=='xgb_equal_source_pooled')&(a.alpha==.05)][['coverage','margin']].mean().to_dict()
d=pd.DataFrame(decomp);summary['xgb_bias2_fraction']=float(d[d.model=='xgb'].bias2.mean()/d[d.model=='xgb'].mse.mean())
# Descriptive equal-source random-intercept decomposition; not an independently fitted ICC.
z=d[d.model=='xgb'].groupby('source')[['bias','within_var','n']].mean();between=max(0.,float(z.bias.var(ddof=1)-(z.within_var/z.n).mean()));within=float(z.within_var.mean());summary['descriptive_icc']=between/(between+within)
summary['weight_mass_matches']=bool(np.allclose(pd.DataFrame(weights).infinite_by_mass,pd.DataFrame(weights).infinite_observed))
summary['strength']=pd.DataFrame(desc).set_index('variable').loc['strength_mpa'].to_dict()
summary['protected_unchanged']=all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in hashes.items())
(O/'analysis_summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETED',flush=True)
