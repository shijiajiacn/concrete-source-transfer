"""GPU float64 arithmetic for a failed GP final fit; unchanged frozen parameters."""
import numpy as np
import torch
import gpytorch

from src.models.gpu_regressors import GPURegressor


class DoublePrecisionGP(GPURegressor):
    def fit_gp(self,x,y,p):
        z=torch.as_tensor(x,device='cuda',dtype=torch.float64)
        t=torch.as_tensor(y,device='cuda',dtype=torch.float64)
        class Exact(gpytorch.models.ExactGP):
            def __init__(self):
                likelihood=gpytorch.likelihoods.GaussianLikelihood().cuda().double()
                super().__init__(z,t,likelihood)
                self.mean_module=gpytorch.means.ConstantMean()
                kernel=(gpytorch.kernels.RBFKernel(ard_num_dims=z.shape[1]) if p['kernel']=='rbf'
                        else gpytorch.kernels.MaternKernel(nu=2.5,ard_num_dims=z.shape[1]))
                self.covar_module=gpytorch.kernels.ScaleKernel(kernel)
            def forward(self,v):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(v),self.covar_module(v))
        self.model=Exact().cuda().double();self.model.likelihood.noise=p['noise']
        self.model.train();self.model.likelihood.train()
        opt=torch.optim.Adam(self.model.parameters(),lr=p['lr'])
        objective=gpytorch.mlls.ExactMarginalLogLikelihood(self.model.likelihood,self.model)
        with gpytorch.settings.max_cholesky_size(4096),gpytorch.settings.cholesky_jitter(double_value=1e-8):
            for _ in range(p['epochs']):
                opt.zero_grad(set_to_none=True);loss=-objective(self.model(z),t)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite float64 GP objective')
                loss.backward();opt.step()
        self.model.eval();self.model.likelihood.eval()
        assert next(self.model.parameters()).dtype==torch.float64

    def predict(self,frame):
        z=torch.as_tensor(self.pre.transform(frame),device='cuda',dtype=torch.float64)
        with torch.no_grad(),gpytorch.settings.max_cholesky_size(4096),gpytorch.settings.cholesky_jitter(double_value=1e-8):
            dist=self.model.likelihood(self.model(z))
            mu=dist.mean.cpu().numpy()*self.pre.yscale+self.pre.ymean
            sd=dist.stddev.cpu().numpy()*self.pre.yscale
        if not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd<0):
            raise FloatingPointError('Nonfinite recovered GP prediction')
        return mu,sd
