"""CPU replica of the fixed-XGBoost controlled pipeline used for R9 refits.

Preprocessing reproduces src.models.supported_inputs.SupportedPreprocessor (median imputation,
missingness indicators, fit-partition standardization, training-constant projection) without torch.
XGBoost uses the R2 fixed configuration with tree_method='hist' on CPU instead of CUDA.
"""
import numpy as np
import xgboost as xgb

FEATURES = ['cement','slag','fly_ash','silica_fume','water','sp','coarse_agg','fine_agg','age_d',
            'temperature_c','w_b','scm_frac','agg_binder','binder','total_mass','paste_vol']
XP = dict(n_estimators=320, max_depth=4, learning_rate=.05, min_child_weight=3, reg_lambda=3,
          subsample=1., colsample_bytree=1.)


class Pre:
    def fit(self, frame, y):
        a = self.raw(frame)
        self.median = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in a.T], dtype=np.float32)
        z = self.impute(a); self.mean = z.mean(0); self.scale = z.std(0).clip(.0001)
        self.ymean = float(np.mean(y)); self.yscale = max(float(np.std(y)), 1.)
        self.active = np.ptp(z, axis=0) > 0
        self.constant_value = self._t(frame.iloc[:1])[0]
        return self

    @staticmethod
    def raw(frame):
        a = frame[FEATURES].to_numpy(dtype=np.float32).copy()
        a[:, 8] = np.log1p(a[:, 8]); return a

    def impute(self, a):
        m = ~np.isfinite(a)
        return np.concatenate([np.where(m, self.median, a), m.astype('float32')], axis=1)

    def _t(self, frame):
        return np.ascontiguousarray((self.impute(self.raw(frame)) - self.mean) / self.scale, dtype=np.float32)

    def transform(self, frame):
        r = self._t(frame); r[:, ~self.active] = self.constant_value[~self.active]; return r


def fit_predict(F, yF, frames, seed, params=XP):
    pre = Pre().fit(F, yF)
    m = xgb.XGBRegressor(device='cpu', tree_method='hist', n_jobs=4, random_state=int(seed), verbosity=0, **params)
    m.fit(pre.transform(F), np.asarray((yF - pre.ymean) / pre.yscale, dtype='float32'))
    return [m.get_booster().inplace_predict(pre.transform(v)) * pre.yscale + pre.ymean for v in frames]
