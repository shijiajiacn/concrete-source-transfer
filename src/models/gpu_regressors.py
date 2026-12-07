"""Small-data GPU regressors with training-fold-only preprocessing.

No identifier, QC flag, provenance field or strength-derived input is a predictor.
All stochastic configuration is supplied by the registered experiment runner.
"""
from __future__ import annotations

import gc
import numpy as np
import torch

FEATURES = ['cement','slag','fly_ash','silica_fume','water','sp',
            'coarse_agg','fine_agg','age_d','temperature_c','w_b',
            'scm_frac','agg_binder','binder','total_mass','paste_vol']
MODEL_NAMES = ['xgb','xgb_mono','lgbm','cat','gp','deep_ens']


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU training fallback')


class Preprocessor:
    def fit(self, frame, y):
        a = self.raw(frame)
        self.median = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.
                                for v in a.T], dtype=np.float32)
        z = self.impute(a)
        self.mean = z.mean(0)
        self.scale = z.std(0).clip(.0001)
        self.ymean = float(np.mean(y))
        self.yscale = max(float(np.std(y)), 1.)
        return self

    @staticmethod
    def raw(frame):
        a = frame[FEATURES].to_numpy(dtype=np.float32).copy()
        a[:, FEATURES.index('age_d')] = np.log1p(a[:, FEATURES.index('age_d')])
        return a

    def impute(self, a):
        missing = ~np.isfinite(a)
        return np.concatenate([np.where(missing, self.median, a), missing.astype('float32')], axis=1)

    def transform(self, frame):
        return np.ascontiguousarray((self.impute(self.raw(frame))-self.mean)/self.scale, dtype=np.float32)


def suggest(name, trial):
    """Frozen search spaces; no test- or calibration-driven early stopping."""
    if name in ['xgb','xgb_mono']:
        return dict(n_estimators=trial.suggest_categorical('n_estimators',[160,320,640]),
                    max_depth=trial.suggest_int('max_depth',3,7),
                    learning_rate=trial.suggest_float('learning_rate',.025,.15,log=True),
                    min_child_weight=trial.suggest_float('min_child_weight',1.,12.,log=True),
                    reg_lambda=trial.suggest_float('reg_lambda',.3,15.,log=True),
                    subsample=trial.suggest_float('subsample',.7,1.),
                    colsample_bytree=trial.suggest_float('colsample_bytree',.7,1.))
    if name=='lgbm':
        return dict(n_estimators=trial.suggest_categorical('n_estimators',[160,320,640]),
                    num_leaves=trial.suggest_categorical('num_leaves',[7,15,31]),
                    learning_rate=trial.suggest_float('learning_rate',.025,.15,log=True),
                    min_child_samples=trial.suggest_int('min_child_samples',10,40),
                    reg_lambda=trial.suggest_float('reg_lambda',.1,15.,log=True))
    if name=='cat':
        return dict(iterations=trial.suggest_categorical('iterations',[200,400,700]),
                    depth=trial.suggest_int('depth',4,7),
                    learning_rate=trial.suggest_float('learning_rate',.025,.15,log=True),
                    l2_leaf_reg=trial.suggest_float('l2_leaf_reg',1.,20.,log=True))
    if name=='gp':
        return dict(epochs=trial.suggest_categorical('epochs',[80,140]),
                    lr=trial.suggest_float('lr',.025,.1,log=True),
                    kernel=trial.suggest_categorical('kernel',['rbf','matern25']),
                    noise=trial.suggest_float('noise',.02,.3,log=True))
    if name=='deep_ens':
        return dict(epochs=trial.suggest_categorical('epochs',[200,400,600]),
                    width=trial.suggest_categorical('width',[64,128]),
                    lr=trial.suggest_float('lr',.0007,.006,log=True),
                    weight_decay=trial.suggest_float('weight_decay',1e-5,.02,log=True))
    raise ValueError(name)


class GPURegressor:
    def __init__(self, name, params, seed, quantile=None):
        require_cuda()
        self.name,self.params,self.seed,self.quantile = name,params.copy(),int(seed),quantile

    def fit(self, frame, y):
        require_cuda()
        self.pre = Preprocessor().fit(frame,np.asarray(y))
        x = self.pre.transform(frame)
        y = np.asarray((y-self.pre.ymean)/self.pre.yscale,dtype='float32')
        p = self.params.copy()
        torch.manual_seed(self.seed)
        if self.name in ['xgb','xgb_mono']:
            import xgboost as xgb
            import cupy as cp
            if self.name=='xgb_mono':
                signs=[1 if f=='age_d' else -1 if f=='w_b' else 0 for f in FEATURES]+[0]*len(FEATURES)
                p['monotone_constraints']=tuple(signs)
            self.model=xgb.XGBRegressor(device='cuda',tree_method='hist',n_jobs=2,
                                       random_state=self.seed,verbosity=0,**p)
            self.model.fit(cp.asarray(x),cp.asarray(y))
            import json
            config=json.loads(self.model.get_booster().save_config())
            assert config['learner']['generic_param']['device'].startswith('cuda')
        elif self.name=='lgbm':
            import lightgbm as lgb
            if self.quantile is not None:p.update(objective='quantile',alpha=self.quantile)
            self.model=lgb.LGBMRegressor(device_type='cuda',n_jobs=2,verbosity=-1,
                                        random_state=self.seed,**p)
            self.model.fit(x,y)
            assert self.model.booster_.params['device_type']=='cuda'
        elif self.name=='cat':
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor(task_type='GPU',devices='0',gpu_ram_part=.25,thread_count=2,verbose=False,
                allow_writing_files=False,random_seed=self.seed,**p)
            self.model.fit(x,y)
            assert self.model.get_all_params()['task_type']=='GPU'
        elif self.name=='gp':
            self.fit_gp(x,y,p)
        elif self.name=='deep_ens':
            self.fit_ensemble(x,y,p)
        else:raise ValueError(self.name)
        torch.cuda.synchronize()
        return self

    def fit_gp(self,x,y,p):
        import gpytorch
        z=torch.as_tensor(x,device='cuda');t=torch.as_tensor(y,device='cuda')
        class Exact(gpytorch.models.ExactGP):
            def __init__(self):
                likelihood=gpytorch.likelihoods.GaussianLikelihood().cuda()
                super().__init__(z,t,likelihood)
                self.mean_module=gpytorch.means.ConstantMean()
                kernel=(gpytorch.kernels.RBFKernel(ard_num_dims=z.shape[1]) if p['kernel']=='rbf'
                        else gpytorch.kernels.MaternKernel(nu=2.5,ard_num_dims=z.shape[1]))
                self.covar_module=gpytorch.kernels.ScaleKernel(kernel)
            def forward(self,v):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(v),self.covar_module(v))
        self.model=Exact().cuda();self.model.likelihood.noise=p['noise']
        self.model.train();self.model.likelihood.train()
        optimizer=torch.optim.Adam(self.model.parameters(),lr=p['lr'])
        objective=gpytorch.mlls.ExactMarginalLogLikelihood(self.model.likelihood,self.model)
        # Cholesky is exact for these small folds; no approximate test-dependent solver choice.
        with gpytorch.settings.max_cholesky_size(4096),gpytorch.settings.cholesky_jitter(1e-4):
            for _ in range(p['epochs']):
                optimizer.zero_grad(set_to_none=True)
                loss=-objective(self.model(z),t)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite GP objective')
                loss.backward();optimizer.step()
        self.model.eval();self.model.likelihood.eval()

    def fit_ensemble(self,x,y,p):
        # Five independent MLP parameter sets are vectorised on the GPU, not five CPU jobs.
        e,w,d=5,p['width'],x.shape[1]
        self.weights=[];self.biases=[]
        for nin,nout in [(d,w),(w,w),(w,1)]:
            weights=torch.empty(e,nin,nout,device='cuda').uniform_(-nin**-.5,nin**-.5)
            bias=torch.empty(e,1,nout,device='cuda').uniform_(-nin**-.5,nin**-.5)
            self.weights.append(torch.nn.Parameter(weights));self.biases.append(torch.nn.Parameter(bias))
        opt=torch.optim.AdamW(self.weights+self.biases,lr=p['lr'],weight_decay=p['weight_decay'])
        z=torch.as_tensor(x,device='cuda');t=torch.as_tensor(y,device='cuda')[None,:]
        for _ in range(p['epochs']):
            opt.zero_grad(set_to_none=True)
            loss=(self.ensemble_forward(z)-t).square().mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite ensemble objective')
            loss.backward();opt.step()

    def ensemble_forward(self,z):
        h=z.unsqueeze(0).expand(5,-1,-1)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            h=torch.bmm(h,w)+b
            if i<2:h=torch.nn.functional.silu(h)
        return h.squeeze(-1)

    def predict(self,frame):
        x=self.pre.transform(frame)
        sd=np.full(len(x),np.nan)
        if self.name in ['xgb','xgb_mono']:
            import cupy as cp
            out=self.model.get_booster().inplace_predict(cp.asarray(x))
            assert isinstance(out,cp.ndarray)
            mu=cp.asnumpy(out)
        elif self.name=='cat':mu=self.model.predict(x,task_type='GPU')
        elif self.name=='lgbm':mu=self.model.booster_.predict(x,num_threads=2)
        elif self.name=='gp':
            import gpytorch
            with torch.no_grad(),gpytorch.settings.max_cholesky_size(4096),gpytorch.settings.cholesky_jitter(1e-4):
                # Includes observation noise; a latent-function interval is not a strength PI.
                dist=self.model.likelihood(self.model(torch.as_tensor(x,device='cuda')))
                mu=dist.mean.cpu().numpy();sd=dist.stddev.cpu().numpy()
        else:
            with torch.no_grad():samples=self.ensemble_forward(torch.as_tensor(x,device='cuda')).cpu().numpy()
            mu=samples.mean(0);sd=samples.std(0,ddof=1)
        mu=np.asarray(mu)*self.pre.yscale+self.pre.ymean
        sd=sd*self.pre.yscale
        if not np.isfinite(mu).all():raise FloatingPointError('Nonfinite predictions')
        return mu,sd

    def close(self):
        for attr in ['model','weights','biases']:
            if hasattr(self,attr):delattr(self,attr)
        gc.collect();torch.cuda.empty_cache()
