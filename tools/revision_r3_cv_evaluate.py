from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import revision_r3_frozen as f
from src.conformal.lower_bounds import conformal_quantile as cq
R=f.R;O=f.O
assert len(list((O/'crossfit').glob('*/plan.json')))==315
assert len(list((O/'fixedsplit').glob('*/plan.json')))==315
for k,p in enumerate(sorted((O/'crossfit').glob('*/plan.json'))):
 pl=json.loads(p.read_text());seed=pl['seed'];source=pl['source'];folds=[pd.read_parquet(p.parent/f'fold{i}.parquet').set_index('record_id') for i in range(5)];ts=[v[(v.role=='T')&v.age_d.eq(28)].sort_index() for v in folds];T=ts[0];assert all(t.index.equals(T.index) for t in ts);mu=np.mean([t.mu.to_numpy() for t in ts],axis=0);rng=np.random.default_rng(seed+int(hashlib.sha256(source.encode()).hexdigest()[:8],16)+3302);candidates=[];sampled=[]
 for v,t in zip(folds,ts):
  c=v[(v.role=='C')&v.age_d.eq(28)];rr=(c.mu-c.y).to_numpy();candidates.append(t.mu.to_numpy()[None,:]-rr[:,None]);ids=[rng.choice(np.flatnonzero(c.source_block.to_numpy()==s)) for s in sorted(c.source_block.unique())];sampled.append(t.mu.to_numpy()[None,:]-rr[ids,None])
 for method,stack in [('Source-fold CV+ pooled',candidates),('Source-fold CV+ OPS',sampled)]:
  z=np.concatenate(stack,axis=0);j=int(np.floor((len(z)+1)*.05+1e-12));L=np.partition(z,j-1,axis=0)[j-1] if j else np.full(len(T),-np.inf);f.evaluate(seed,source,method,'28 days',T,mu,L)
 v=pd.read_parquet(O/'fixedsplit'/p.parent.name/'predictions.parquet').set_index('record_id');C=v[(v.role=='C')&v.age_d.eq(28)];T=v[(v.role=='T')&v.age_d.eq(28)].sort_index();mu=T.mu.to_numpy();rr=(C.mu-C.y).to_numpy();ids=[rng.choice(np.flatnonzero(C.source_block.to_numpy()==s)) for s in sorted(C.source_block.unique())]
 for method,r in [('Fixed split pooled',rr),('Fixed split OPS',rr[ids])]:f.evaluate(seed,source,method,'28 days',T,mu,mu-cq(r))
 if (k+1)%50==0:print(k+1,flush=True)
f.summarize(pd.DataFrame(f.rows),'crossfit');pd.concat(f.bounds).to_parquet(O/'crossfit_bounds.parquet',index=False);print('COMPLETED',flush=True)
# Paired source summaries for the empirical CV+ comparisons.
z=pd.DataFrame(f.rows).query('target==40');rng=np.random.default_rng(20261125);out=[]
for agg in ['pooled','OPS']:
 a=z[z.method=='Fixed split '+agg].groupby('source')[['coverage','margin','mse']].mean();b=z[z.method=='Source-fold CV+ '+agg].groupby('source')[['coverage','margin','mse']].mean();d=b-a;ids=rng.integers(len(d),size=(10000,len(d)))
 for metric in ['coverage','margin','mse']:
  v=d[metric].to_numpy();boot=v[ids].mean(1);factor=100 if metric=='coverage' else 1;out.append(dict(aggregation=agg,metric=metric,difference=factor*v.mean(),lo=factor*np.quantile(boot,.025),hi=factor*np.quantile(boot,.975)))
pd.DataFrame(out).to_csv(O/'crossfit_paired.csv',index=False)
