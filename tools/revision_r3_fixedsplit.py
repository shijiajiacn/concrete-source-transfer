from pathlib import Path
import sys,json
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import src.models.gpu_regressors as gm
from src.models.supported_inputs import SupportedPreprocessor
gm.Preprocessor=SupportedPreprocessor
assert torch.cuda.is_available();print(torch.cuda.get_device_name(0),flush=True)
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id',drop=False);y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa;params=json.loads((R/'results/revision_r2/protocol.json').read_text())['xgb'];O=R/'results/revision_r3/fixedsplit'
for k,p in enumerate(sorted((R/'results/p3').glob('loso_*/plan.json'))):
 pl=json.loads(p.read_text())['plan'];out=O/p.parent.name;out.mkdir(exist_ok=True,parents=True)
 if (out/'predictions.parquet').exists():continue
 C=x.loc[pl['calibration_record_ids']];T=x.loc[pl['test_record_ids']];F=x.loc[pl['fit_record_ids']];F=F[~F.mix_id.isin(C.mix_id)];assert set(F.mix_id).isdisjoint(set(C.mix_id)|set(T.mix_id));m=gm.GPURegressor('xgb',params,pl['seed']).fit(F,y.loc[F.index].to_numpy());rows=[]
 for role,z in [('C',C),('T',T)]:
  q=z[['record_id','source_block','mix_id','age_d']].copy();q['mu']=m.predict(z)[0];q['y']=y.loc[z.index].to_numpy();q['role']=role;rows.append(q)
 m.close();v=pd.concat(rows);v.to_parquet(out/'predictions.parquet',index=False);old=pd.read_parquet(R/'results/revision_r2/fixed_fit19'/p.parent.name/'xgb.parquet').set_index('record_id');assert np.allclose(old.loc[T.index,'mu'],v[v.role=='T'].set_index('record_id').loc[T.index,'mu'],atol=1e-5)
 (out/'plan.json').write_text(json.dumps(dict(source=pl['held_source'],seed=pl['seed'],fit_ids=F.index.tolist(),cal_ids=C.index.tolist(),test_ids=T.index.tolist())))
 if (k+1)%25==0:print(k+1,315,flush=True)
print('COMPLETED',flush=True)
