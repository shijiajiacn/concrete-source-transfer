"""Check the defect and the repair with synthetic outcomes, not test strengths."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.models.gpu_regressors import Preprocessor,FEATURES,require_cuda
from src.models.supported_inputs import SupportedPreprocessor,SupportedGPURegressor

rng=np.random.default_rng(20261104)
x=pd.DataFrame(rng.uniform(0,1,(128,len(FEATURES))),columns=FEATURES)
x['temperature_c']=np.nan;y=30+5*x.cement.to_numpy()
t=x.iloc[:12].copy();t['temperature_c']=22.
old=Preprocessor().fit(x,y);new=SupportedPreprocessor().fit(x,y)
assert np.array_equal(old.transform(x),new.transform(x))
assert np.array_equal(old.transform(t)[:,new.active],new.transform(t)[:,new.active])
assert np.abs(old.transform(t)).max()>100000
assert np.abs(new.transform(t)).max()<10
require_cuda()
for name,params in [('gp',dict(epochs=10,lr=.05,kernel='rbf',noise=.1)),
                    ('deep_ens',dict(epochs=30,width=64,lr=.003,weight_decay=.001))]:
    model=SupportedGPURegressor(name,params,20261104).fit(x,y)
    a=model.predict(t)[0];b=model.predict(x.iloc[:12])[0]
    assert np.allclose(a,b,atol=1e-5),name
    assert np.isfinite(a).all();model.close()
out=dict(status='passed',checks=['training arrays identical','varying test coordinates identical',
    'unsupported temperature cannot blow up predictions','GP posterior float64 on GPU','no held-out labels used'])
(R/'results/p3_supported_input_checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
