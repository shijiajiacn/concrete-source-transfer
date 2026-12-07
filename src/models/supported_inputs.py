"""Project training-constant coordinates onto their observed training values.

Training arrays and all varying coordinates remain bitwise identical to v1.
No label is used to decide the support mask. This is a preprocessing repair,
not a newly claimed scientific method.
"""
import numpy as np
import torch
from linear_operator.utils.errors import NotPSDError

from src.models.gpu_regressors import Preprocessor,GPURegressor,require_cuda,FEATURES
from src.models.gp_precision_recovery import DoublePrecisionGP


class SupportedPreprocessor(Preprocessor):
    def fit(self,frame,y):
        super().fit(frame,y)
        raw=self.impute(self.raw(frame))
        self.active=np.ptp(raw,axis=0)>0
        self.constant_value=super().transform(frame.iloc[:1])[0]
        return self

    def transform(self,frame):
        result=super().transform(frame)
        result[:,~self.active]=self.constant_value[~self.active]
        return result


class SupportedGPURegressor(GPURegressor):
    def fit(self,frame,y):
        require_cuda();self.pre=SupportedPreprocessor().fit(frame,np.asarray(y))
        x=self.pre.transform(frame)
        y=np.asarray((y-self.pre.ymean)/self.pre.yscale,dtype='float32')
        p=self.params.copy();torch.manual_seed(self.seed);self.recoveries=[]
        if self.name=='gp':
            try:super().fit_gp(x,y,p)
            except NotPSDError:
                DoublePrecisionGP.fit_gp(self,x,y,p)
                self.recoveries.append('fit_NotPSD_recovered_float64_same_parameters')
        elif self.name=='deep_ens':self.fit_ensemble(x,y,p)
        else:raise ValueError('Only GP and ensemble require refitting; constant coordinates cannot split a tree')
        torch.cuda.synchronize();return self

    def predict(self,frame):
        if self.name=='gp':
            # Use stable posterior arithmetic uniformly, including observation noise.
            self.model.double()
            assert self.model.train_inputs[0].dtype==torch.float64
            assert self.model.train_targets.dtype==torch.float64
            self.model.prediction_strategy=None
            return DoublePrecisionGP.predict(self,frame)
        return super().predict(frame)


def support_audit(frame,held):
    pre=SupportedPreprocessor().fit(frame,np.zeros(len(frame)))
    raw=Preprocessor().fit(frame,np.zeros(len(frame))).transform(held)
    fixed=pre.transform(held)
    names=FEATURES+[f'{c}_missing' for c in FEATURES]
    return dict(inactive_coordinates=[names[i] for i in np.flatnonzero(~pre.active)],
                old_max_abs=float(np.abs(raw).max()),new_max_abs=float(np.abs(fixed).max()),
                changed_rows=int(np.any(raw!=fixed,axis=1).sum()))
