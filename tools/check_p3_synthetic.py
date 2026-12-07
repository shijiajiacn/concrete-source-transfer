"""GPU model implementation checks on synthetic outcomes only."""
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.models.gpu_regressors import GPURegressor,FEATURES,require_cuda
require_cuda();torch.set_num_threads(2)
rng=np.random.default_rng(42)
x=pd.DataFrame(rng.uniform(0,1,(384,len(FEATURES))),columns=FEATURES)
x['age_d']=rng.uniform(1,90,len(x));x['temperature_c']=np.nan
y=20+10*x.cement.to_numpy()-6*x.w_b.to_numpy()+rng.normal(0,.2,len(x))
params={'xgb':dict(n_estimators=40,max_depth=4,learning_rate=.1),
 'xgb_mono':dict(n_estimators=40,max_depth=4,learning_rate=.1),
 'lgbm':dict(n_estimators=40,num_leaves=15,learning_rate=.1),
 'cat':dict(iterations=40,depth=4,learning_rate=.1),
 'gp':dict(epochs=30,lr=.08,kernel='rbf',noise=.1),
 'deep_ens':dict(epochs=100,width=64,lr=.003,weight_decay=.001)}
out={'purpose':'synthetic implementation checks before real-data fitting','models':{}}
for name,p in params.items():
    t=time.monotonic();m=GPURegressor(name,p,42).fit(x,y)
    pred,sd=m.predict(x)
    rmse=float(np.sqrt(np.mean((pred-y)**2)))
    assert rmse<np.std(y),name
    if name in ['gp','deep_ens']:assert np.isfinite(sd).all() and (sd>=0).all()
    if name=='xgb_mono':
        shifted=x.copy();shifted['w_b']=x.w_b+.1
        assert (m.predict(shifted)[0]<=pred+1e-5).all()
        shifted=x.copy();shifted['age_d']=x.age_d+10
        assert (m.predict(shifted)[0]>=pred-1e-5).all()
    out['models'][name]={'status':'passed','rmse':rmse,'seconds':time.monotonic()-t}
    m.close();print(name,out['models'][name],flush=True)
out['status']='passed';(R/'results/p3_synthetic_model_checks.json').write_text(json.dumps(out,indent=2)+'\n')
