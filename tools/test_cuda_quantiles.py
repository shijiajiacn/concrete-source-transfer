"""Validate CUDA quantile objectives on synthetic data before real-data CQR."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

assert torch.cuda.is_available()
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(20261104)
x=pd.DataFrame(rng.normal(size=(4096,10)).astype('float32'))
y=(2*x.iloc[:,0].to_numpy()+x.iloc[:,1].to_numpy()**2+rng.normal(size=4096)*.5)
out={'purpose':'synthetic CUDA objective preflight, not concrete experimental results',
     'gpu_name':torch.cuda.get_device_name(0),'lightgbm_version':lgb.__version__,'quantiles':{}}
for q in [.05,.95]:
    m=lgb.LGBMRegressor(objective='quantile',alpha=q,device_type='cuda',n_estimators=40,
                        max_depth=5,num_leaves=15,n_jobs=2,verbosity=-1,random_state=20261104)
    try:
        m.fit(x,y)
        pred=m.predict(x)
        baseline=np.quantile(y,q)
        pinball=lambda e:float(np.maximum(q*e,(q-1)*e).mean())
        initial=pinball(y-baseline);final=pinball(y-pred)
        assert final<initial
        out['quantiles'][str(q)]={'status':'passed','training_device':m.booster_.params['device_type'],
                                  'initial_synthetic_pinball':initial,'final_synthetic_pinball':final}
    except Exception as e:
        out['quantiles'][str(q)]={'status':'failed','error':str(e)}
(ROOT/'results/gpu_quantile_check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
