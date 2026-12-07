from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,openpyxl
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R),str(R/'tools')]
import evaluate_p3 as e
D=R/'results/revision_r6';x=pd.read_parquet(R/'data/processed/primary_audited.parquet').set_index('record_id');rows=[]
for name,v in [('All records',x),('28-day records',x[x.age_d==28])]:
 s=v.strength_mpa;rows.append(dict(cohort=name,n=len(s),mean=s.mean(),median=s.median(),q25=s.quantile(.25),q75=s.quantile(.75),minimum=s.min(),maximum=s.max(),missing=100*s.isna().mean()))
pd.DataFrame(rows).to_csv(D/'strength_target_statistics.csv',index=False)
w=openpyxl.load_workbook(R/'data/raw/D2/SCM-based concrete.xlsx',data_only=True);s=w.active;extreme=[]
for row in [931,934,1139]:
 vals={key:s.cell(row,col).value for key,col in [('mix',1),('cement',2),('water',3),('coarse_agg',4),('fine_agg',5),('fly_ash',6),('silica_fume',7),('strength_mpa',10)]};vals['row']=row;extreme.append(vals)
assert extreme[0]['fine_agg']==extreme[1]['fine_agg']==0
assert extreme[2]['cement']==19 and extreme[2]['fly_ash']==152 and extreme[2]['silica_fume']==19
(D/'extreme_workbook_cells.json').write_text(json.dumps(extreme,indent=2))
rows=[]
for p in sorted((R/'results/p3').glob('loso_*/plan.json')):
 q=json.loads(p.read_text())['plan'];ci=q['calibration_record_ids'];ti=q['test_record_ids'];pr=pd.read_parquet(p.parent/'xgb/predictions.parquet').set_index('record_id');r=pr.loc[ci,'mu'].to_numpy()-x.loc[ci,'strength_mpa'].to_numpy();mu=pr.loc[ti,'mu'].to_numpy();yt=x.loc[ti,'strength_mpa'].to_numpy();groups=x.loc[ci,'source_block'].to_numpy();ss=sorted(set(groups));assert len(ss)==19
 rng=np.random.default_rng(q['seed']+e.stable_int(q['held_source'])+20261120);pick=np.column_stack([rng.choice(np.flatnonzero(groups==s),size=200,replace=True) for s in ss]);threshold=r[pick].max(1);coverage=(yt[None,:]>=mu[None,:]-threshold[:,None]).mean(1)
 for j in range(200):rows.append(dict(seed=q['seed'],source=q['held_source'],repeat=j,coverage=coverage[j],margin=threshold[j]))
z=pd.DataFrame(rows);z.to_csv(D/'ops_redraw_by_partition.csv',index=False);v=z.groupby('repeat')[['coverage','margin']].mean();v.to_csv(D/'ops_redraw_benchmark.csv');out={k:{'mean':v[k].mean(),'min':v[k].min(),'max':v[k].max(),'sd':v[k].std(ddof=1)} for k in ['coverage','margin']}
base=pd.read_csv(R/'results/revision_r4/operating_summary.csv').query('design=="Primary all-age calibration" and method=="Pooled CP-XGB" and target==40').iloc[0].coverage
prior=pd.read_csv(R/'results/revision_r2/ops_paired_redraws.csv').groupby('repeat').difference.mean()
assert np.allclose(v.coverage.to_numpy()-base,prior.to_numpy(),atol=1e-12)
(D/'ops_redraw_summary.json').write_text(json.dumps(out,indent=2))
cost=pd.read_csv(R/'results/revision_r2/calibration_training_cost.csv');out={k:float(np.sqrt(cost[k].mean())) for k in ['with_cal_mse','all_fit_mse']};(D/'reservation_cost_rmse.json').write_text(json.dumps(out,indent=2))
print('COMPLETED',out)
