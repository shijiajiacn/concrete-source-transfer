from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));from src.conformal.lower_bounds import conformal_quantile as cq
O=R/'results/revision_r4';rows=[]
plans=sorted((O/'depth').glob('*/plan.json'));assert len(plans)==315
for p in plans:
 pl=json.loads(p.read_text())
 for depth in [2,4,6]:
  fn=R/'results/revision_r2/controlled'/p.parent.name/'xgb.parquet' if depth==4 else p.parent/f'depth{depth}.parquet';d=pd.read_parquet(fn);T=d[d.role=='T']
  for role,origin in [('A','Represented'),('B','Excluded')]:
   C=d[d.role==role];q=cq((C.mu-C.y).to_numpy());rows.append(dict(source=pl['source'],seed=pl['seed'],depth=depth,origin=origin,coverage=(T.y>=T.mu-q).mean(),margin=q,mse=np.mean((T.mu-T.y)**2)))
z=pd.DataFrame(rows);z.to_csv(O/'depth_by_source.csv',index=False);out=[];rng=np.random.default_rng(20261127)
for depth,g in z.groupby('depth'):
 v=g.groupby(['source','origin'])[['coverage','margin','mse']].mean().unstack();ids=np.random.default_rng(20261121).integers(len(v),size=(10000,len(v)))
 dc=100*(v.coverage.Excluded-v.coverage.Represented).to_numpy();dm=(v.margin.Excluded-v.margin.Represented).to_numpy();out.append(dict(depth=depth,rmse=np.sqrt(v.mse.Represented.mean()),represented=v.coverage.Represented.mean(),excluded=v.coverage.Excluded.mean(),coverage_difference=dc.mean(),coverage_lo=np.quantile(dc[ids].mean(1),.025),coverage_hi=np.quantile(dc[ids].mean(1),.975),rep_margin=v.margin.Represented.mean(),exc_margin=v.margin.Excluded.mean(),margin_difference=dm.mean(),margin_lo=np.quantile(dm[ids].mean(1),.025),margin_hi=np.quantile(dm[ids].mean(1),.975)))
pd.DataFrame(out).to_csv(O/'depth_summary.csv',index=False)
v=z.groupby(['source','depth','origin']).coverage.mean().unstack();effect=(v.Excluded-v.Represented).unstack();out=[]
for a,b in [(2,4),(4,6),(2,6)]:
 d=100*(effect[b]-effect[a]).to_numpy();ids=rng.integers(len(d),size=(10000,len(d)));out.append(dict(depth_from=a,depth_to=b,change=d.mean(),lo=np.quantile(d[ids].mean(1),.025),hi=np.quantile(d[ids].mean(1),.975)))
pd.DataFrame(out).to_csv(O/'depth_interactions.csv',index=False);print('COMPLETED')
