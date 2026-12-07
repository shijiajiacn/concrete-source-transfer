from pathlib import Path
import sys,json
import pandas as pd,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import src.models.gpu_regressors as gm
from src.models.supported_inputs import SupportedPreprocessor
gm.Preprocessor=SupportedPreprocessor
assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),flush=True)
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False);y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
params=json.loads((R/'results/revision_r2/protocol.json').read_text())['xgb'];O=R/'results/revision_r4';(O/'depth_protocol.json').write_text(json.dumps(dict(depths=[2,4,6],parameters=params,partitions='Exact R2 controlled fit/A/B/test memberships',depth4='Frozen R2 predictions reused',selection='All settings retained; no best-depth selection; specified before this scan outcomes',gpu=torch.cuda.get_device_name(0)),indent=2))
for k,p in enumerate(sorted((R/'results/revision_r2/controlled').glob('*/plan.json'))):
 pl=json.loads(p.read_text());F=x.loc[pl['fit_ids']];out=O/'depth'/p.parent.name;out.mkdir(parents=True,exist_ok=True)
 for depth in [2,6]:
  dest=out/f'depth{depth}.parquet'
  if dest.exists():continue
  cfg={**params,'max_depth':depth};m=gm.GPURegressor('xgb',cfg,pl['seed']).fit(F,y.loc[F.index].to_numpy());rows=[]
  for role,ids in pl['groups'].items():
   z=x.loc[ids];q=z[['record_id','source_block','mix_id','age_d']].copy();q['mu']=m.predict(z)[0];q['y']=y.loc[ids].to_numpy();q['role']=role;rows.append(q)
  m.close();pd.concat(rows).to_parquet(dest,index=False)
 (out/'plan.json').write_text(json.dumps(pl))
 if (k+1)%20==0:print(k+1,315,flush=True)
print('COMPLETED',flush=True)
