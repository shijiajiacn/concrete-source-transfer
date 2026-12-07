from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));from src.conformal.lower_bounds import conformal_quantile
O=R/'results/revision_r2';y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa;x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');ch={(z['seed'],z['source']):z for z in json.loads((R/'results/p3_calibration_choices.json').read_text()) if z['scheme']=='loso'};rows=[]
for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
 pl=json.loads(p.read_text())['plan'];ci=pl['calibration_record_ids'];ti=pl['test_record_ids'];s=pl['held_source'];seed=pl['seed'];xp=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');lp=pd.read_parquet(p.parent/'lgbm/predictions.parquet').set_index('record_id');r=xp.loc[ci,'mu'].to_numpy()-y.loc[ci].to_numpy();mu=xp.loc[ti,'mu'].to_numpy();yt=y.loc[ti].to_numpy();cq=lp.loc[ci,'q05'].to_numpy()-y.loc[ci].to_numpy();lq=lp.loc[ti,'q05'].to_numpy();lm=lp.loc[ti,'mu'].to_numpy();ids=ch[(seed,s)]['selected_calibration_record_ids'];ops=xp.loc[ids,'mu'].to_numpy()-y.loc[ids].to_numpy();g=x.loc[ci,'source_block'];w=1/g.map(g.value_counts()).to_numpy();ix=np.argsort(r);cw=np.cumsum(w[ix]);N=g.nunique()
 for a in [.01,.02,.05,.1,.2]:
  cdf=r[ix[min(np.searchsorted(cw,(1-a)*N),len(r)-1)]];threshold=(1-a)*(N+1);es=np.inf if threshold>N+1e-10 else r[ix[min(np.searchsorted(cw,threshold-1e-10),len(r)-1)]]
  for name,q,pr,center in [('Pooled CP-XGB',conformal_quantile(r,a),mu,mu),('OPS CP-XGB',conformal_quantile(ops,a),mu,mu),('CDF pooling',cdf,mu,mu),('ES+',es,mu,mu),('CQR',conformal_quantile(cq,a),lq,lm)]:
   L=pr-q;rows.append(dict(seed=seed,source=s,method=name,alpha=a,coverage=np.mean(yt>=L),margin=np.mean(center-L),infinite=np.mean(np.isneginf(L))))
d=pd.DataFrame(rows);d.to_csv(O/'multilevel_by_source.csv',index=False);d.groupby(['method','alpha'])[['coverage','margin','infinite']].mean().to_csv(O/'multilevel_summary.csv');print('COMPLETED')
