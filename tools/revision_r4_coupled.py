from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/revision_r4';rows=[]
for p in sorted((R/'results/revision_r2/source_counts').glob('*/plan.json')):
 pl=json.loads(p.read_text());d=pd.read_parquet(p.parent/'xgb.parquet');T=d[d.role=='T'];C=d[d.role=='C'];rng=np.random.default_rng(pl['seed']+int(hashlib.sha256(pl['source'].encode()).hexdigest()[:8],16)+4400);ss=pl['nested_calibration_sources'];g=C.source_block.to_numpy();r=(C.mu-C.y).to_numpy();pick=np.column_stack([rng.choice(np.flatnonzero(g==s),200,replace=True) for s in ss]);sample=r[pick];qs={n:np.sort(sample[:,:n],axis=1)[:,int(np.ceil((n+1)*.95-1e-12))-1] for n in [19,29,39]};assert np.all(qs[29]>=qs[19])
 for n,q in qs.items():rows.append(dict(seed=pl['seed'],source=pl['source'],S=n,rank=int(np.ceil((n+1)*.95-1e-12)),coverage=np.mean([(T.y>=T.mu-v).mean() for v in q]),margin=q.mean(),draw_sd=q.std(ddof=1)))
z=pd.DataFrame(rows);z.to_csv(O/'coupled_source_counts.csv',index=False);z.groupby(['S','rank'])[['coverage','margin','draw_sd']].mean().to_csv(O/'coupled_source_summary.csv');print('COMPLETED')
