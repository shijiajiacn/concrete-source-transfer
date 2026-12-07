"""Targeted material/context diagnostics from frozen predictions; no training."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.models.gpu_regressors import FEATURES
from src.conformal.lower_bounds import conformal_quantile as cq
D=R/'results/revision_r5';D.mkdir(exist_ok=True)
x=pd.read_parquet(R/'data/processed/primary_audited.parquet').set_index('record_id')
rows=[]
for f in FEATURES:
 v=x[f];rows.append(dict(feature=f,minimum=v.min(),q25=v.quantile(.25),median=v.median(),q75=v.quantile(.75),maximum=v.max(),mean=v.mean(),missing=100*v.isna().mean()))
pd.DataFrame(rows).to_csv(D/'material_features.csv',index=False)
z=pd.read_parquet(R/'results/revision_r2/screening28_record_bounds.parquet').query('method=="Pooled CP-XGB"').copy()
z['known_geometry']=z.record_id.map(x.strength_scale).eq('published_cylinder_equivalent_MPa');z['mix_id']=z.record_id.map(x.mix_id)
decomp=[]
def decomposition(g,cohort,seed,source):
 r=(g.mu-g.y).to_numpy();m=g.mix_id.to_numpy();n=len(r);M=len(set(m));centered=pd.Series(r-r.mean()).groupby(m).sum();cor=M/(M-1)*np.square(centered).sum()/n**2 if M>1 else np.nan
 decomp.append(dict(cohort=cohort,seed=seed,source=source,n=n,mixes=M,bias2=r.mean()**2,mse=np.mean(r*r),corrected=r.mean()**2-cor))
for (seed,source),g in z.groupby(['seed','source']):
 decomposition(g,'Full primary evaluation',seed,source)
 if g.known_geometry.any():decomposition(g[g.known_geometry],'Published cylinder-equivalent evaluation',seed,source)
 if source!='dataset:D1':decomposition(g,'Primary evaluation without UCI test block',seed,source)
screen=[]
for p in sorted((R/'results/revision_r2/no_uci').glob('*/plan.json')):
 q=json.loads(p.read_text());v=pd.read_parquet(p.parent/'xgb.parquet');t=v[v.role=='T'];decomposition(t,'Controlled fit and calibration without UCI',q['seed'],q['source'])
 for role,method in [('A','Represented'),('B','Excluded')]:
  c=v[v.role==role];t28=t[t.age_d==28];L=t28.mu.to_numpy()-cq((c.mu-c.y).to_numpy());yy=t28.y.to_numpy();a=L>=40
  screen.append(dict(seed=q['seed'],source=q['source'],origin=method,acceptance=a.mean(),joint_failure=(a&(yy<40)).mean()))
de=pd.DataFrame(decomp);de.to_csv(D/'geometry_decomposition_by_source.csv',index=False);out=[]
for cohort,g in de.groupby('cohort'):
 v=g.groupby('source')[['bias2','mse','corrected']].mean();out.append(dict(cohort=cohort,sources=len(v),records=int(g[g.seed==g.seed.min()].n.sum()),fraction=v.bias2.mean()/v.mse.mean(),corrected_fraction=v.corrected.mean()/v.mse.mean(),rmse=np.sqrt(v.mse.mean())))
pd.DataFrame(out).to_csv(D/'geometry_decomposition_summary.csv',index=False)
sc=pd.DataFrame(screen);sc.to_csv(D/'no_uci_screening_by_source.csv',index=False);out=[];rng=np.random.default_rng(20261122)
for origin,g in sc.groupby('origin'):
 v=g.groupby('source')[['acceptance','joint_failure']].mean();idx=rng.integers(len(v),size=(10000,len(v)));a=v.acceptance.to_numpy();f=v.joint_failure.to_numpy();ba=a[idx].mean(1);bf=f[idx].mean(1);good=ba>0
 out.append(dict(origin=origin,acceptance=a.mean(),failure=f.mean()/a.mean(),accept_lo=np.quantile(ba,.025),accept_hi=np.quantile(ba,.975),fail_lo=np.quantile(bf[good]/ba[good],.025),fail_hi=np.quantile(bf[good]/ba[good],.975)))
pd.DataFrame(out).to_csv(D/'no_uci_screening_summary.csv',index=False)
# Calibration upper-tail contributions: evaluate each original pooled cutoff, before test labels.
age=[]
for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
 q=json.loads(p.read_text())['plan'];ids=q['calibration_record_ids'];pred=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');r=pred.loc[ids,'mu']-x.loc[ids,'strength_mpa'];ages=x.loc[ids,'age_d'];cut=cq(r.to_numpy());cats=pd.cut(ages,[-np.inf,7,27.999,28,90,np.inf],labels=['1–7','8–27','28','29–90','91–365']);tail=r>=cut
 for label in cats.cat.categories:
  m=(cats==label).to_numpy();age.append(dict(seed=q['seed'],source=q['held_source'],age_band=label,records=int(m.sum()),tail_records=int((tail.to_numpy()&m).sum()),calibration_share=m.mean(),tail_share=(tail.to_numpy()&m).sum()/tail.sum()))
a=pd.DataFrame(age);a.to_csv(D/'calibration_age_tail_by_partition.csv',index=False);a.groupby('age_band')[['calibration_share','tail_share']].mean().to_csv(D/'calibration_age_tail_summary.csv')
# Material profiles of the five largest source RMSEs (descriptive selection).
err=z.assign(squared=(z.mu-z.y)**2,residual=z.mu-z.y).groupby(['source','seed'])[['squared','residual']].mean().groupby('source').mean();err['rmse']=np.sqrt(err.squared);out=[]
for source,v in err.nlargest(5,'rmse').iterrows():
 t=x[x.source_block==source];out.append(dict(source=source,n=len(t),rmse=v.rmse,mean_residual=v.residual,w_b_min=t.w_b.min(),w_b_max=t.w_b.max(),scm_median=t.scm_frac.median(),age_min=t.age_d.min(),age_max=t.age_d.max(),known_geometry_fraction=t.strength_scale.eq('published_cylinder_equivalent_MPa').mean()))
pd.DataFrame(out).to_csv(D/'extreme_source_profiles.csv',index=False)
# Compare the two aggregation definitions, without altering any saved model output.
p=pd.read_csv(R/'results/p3_predictive_by_source.csv');out=[]
for (scheme,model),g in p.groupby(['scheme','model']):
 v=g.groupby(['seed','source']).mse.mean().groupby('seed').mean();out.append(dict(scheme=scheme,model=model,rmse=np.sqrt(v.mean()),mean_seed_rmse=np.sqrt(v).mean(),seed_sd=np.sqrt(v).std(ddof=1)))
pd.DataFrame(out).to_csv(D/'rmse_conventions.csv',index=False)
# Re-express all primary coverage intervals with 10,000 source resamples.
c=pd.read_csv(R/'results/p3_coverage_by_source.csv').query('scheme=="loso"');out=[]
for method,g in c.groupby('method'):
 v=g.groupby('source').coverage.mean().to_numpy();idx=np.random.default_rng(20261122).integers(len(v),size=(10000,len(v)));bs=v[idx].mean(1)
 out.append(dict(method=method,coverage=v.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),resamples=10000))
pd.DataFrame(out).to_csv(D/'primary_coverage_10000.csv',index=False)
# Matched-observation intervals used 5,000 draws in the original diagnostic.
matched=pd.read_csv(R/'results/e1_review_matched_rows.csv');old=pd.read_csv(R/'results/e1_review_matched_inference_trees.csv');out=[]
for _,v in old.iterrows():
 g=matched[(matched.diagnostic_scheme==v.diagnostic_scheme)&(matched.model==v.model)].groupby('source')[['diagnostic_MSE','loso_MSE']].mean();delta=(g.loso_MSE-g.diagnostic_MSE).to_numpy();idx=np.random.default_rng(20261104).integers(len(delta),size=(10000,len(delta)));bs=delta[idx].mean(1);q=v.to_dict();assert np.isclose(delta.mean(),v.mean_MSE_increase);q['bootstrap_MSE_increase_lower']=np.quantile(bs,.025);q['bootstrap_MSE_increase_upper']=np.quantile(bs,.975);out.append(q)
pd.DataFrame(out).to_csv(D/'matched_inference_10000.csv',index=False)
print('COMPLETED: frozen-data diagnostics; no model fits')
