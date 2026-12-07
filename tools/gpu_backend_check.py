"""Validate intended training backends with synthetic labels, outside research hypotheses."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import subprocess
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [20261104, 20261105, 20261106, 20261107, 20261108]


def run_deep_ensemble(torch):
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        x = torch.randn(8192, 12, device='cuda')
        y = (2 * x[:, :1] + x[:, 1:2].square() - x[:, 2:3].sin())
        model = torch.nn.Sequential(torch.nn.Linear(12, 256), torch.nn.ReLU(),
                    torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        with torch.no_grad(): before = (model(x)-y).square().mean().item()
        for _ in range(50):
            opt.zero_grad(set_to_none=True)
            loss = (model(x)-y).square().mean()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        with torch.no_grad(): after = (model(x)-y).square().mean().item()
        assert after < before
        results.append(dict(seed=seed, initial_loss=before, final_loss=after,
                            parameter_device=str(next(model.parameters()).device)))
    return dict(status='passed', training_device='cuda:0', seeds=results)


def run_gp(torch):
    import gpytorch
    torch.manual_seed(SEEDS[0])
    x = torch.rand(256, 3, device='cuda')
    y = torch.sin(5 * x[:, 0]) + x[:, 1]
    class GP(gpytorch.models.ExactGP):
        def __init__(self):
            likelihood = gpytorch.likelihoods.GaussianLikelihood().cuda()
            super().__init__(x, y, likelihood)
            self.mean_module = gpytorch.means.ConstantMean()
            self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        def forward(self, z):
            return gpytorch.distributions.MultivariateNormal(self.mean_module(z), self.covar_module(z))
    m = GP().cuda().train()
    optimizer = torch.optim.Adam(m.parameters(), lr=0.08)
    objective = gpytorch.mlls.ExactMarginalLogLikelihood(m.likelihood, m)
    losses = []
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        loss = -objective(m(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    assert losses[-1] < losses[0]
    return dict(status='passed', training_device=str(next(m.parameters()).device),
                initial_loss=losses[0], final_loss=losses[-1])


def run_tree(name, torch):
    import numpy as np
    rng = np.random.default_rng(SEEDS[0])
    x = rng.normal(size=(4096, 12)).astype('float32')
    y = (2 * x[:, 0] + x[:, 1]**2 - np.sin(x[:, 2])).astype('float32')
    if name == 'xgboost':
        import xgboost as xgb
        import cupy as cp
        m = xgb.XGBRegressor(device='cuda', tree_method='hist', n_estimators=32,
                             max_depth=5, random_state=SEEDS[0])
        cx,cy=cp.asarray(x),cp.asarray(y)
        m.fit(cx,cy)
        config = json.loads(m.get_booster().save_config())
        device = config['learner']['generic_param']['device']
        assert device.startswith('cuda'), f'XGBoost device fallback: {device}'
        prediction_gpu=m.get_booster().inplace_predict(cx)
        assert isinstance(prediction_gpu,cp.ndarray) and prediction_gpu.device.id==0
        cp.cuda.Stream.null.synchronize()
        pred=cp.asnumpy(prediction_gpu)
    elif name == 'catboost':
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(task_type='GPU', devices='0', iterations=32, depth=5,
                              random_seed=SEEDS[0], verbose=False, allow_writing_files=False)
        m.fit(x, y)
        device = m.get_all_params()['task_type']
        assert device == 'GPU'
        pred = m.predict(x,task_type='GPU')
    else:
        import lightgbm as lgb
        errors = {}
        for variant in ['cuda', 'gpu']:
            try:
                m = lgb.LGBMRegressor(device_type=variant, n_estimators=32, max_depth=5,
                                      random_state=SEEDS[0], verbosity=-1, n_jobs=2)
                m.fit(x, y)
                pred = m.predict(x)
                device = variant
                break
            except Exception as exc:
                errors[variant] = str(exc)
        else:
            return dict(status='gpu_backend_unavailable', attempts=errors)
    return dict(status='passed', training_device=device,
                synthetic_training_rmse=float(np.sqrt(np.mean((pred-y)**2))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', action='append', choices=['deep_ens','gpytorch','xgboost','catboost','lightgbm'])
    parser.add_argument('--output', default='results/gpu_backend_check.json')
    args = parser.parse_args()
    import torch
    assert torch.cuda.is_available(), 'No GPU training may start while CUDA is unavailable.'
    report = dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
        gpu_name=torch.cuda.get_device_name(0), cuda_available=True,
        purpose='Synthetic backend preflight only; no concrete data or research evaluation',
        backends={}, telemetry=[])
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                p = subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu',
                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=4)
                report['telemetry'].append(dict(utc=datetime.now(timezone.utc).isoformat(),
                                                returncode=p.returncode, sample=p.stdout.strip()))
            except Exception as exc:
                report['telemetry'].append(dict(error=str(exc)))
            stop.wait(1)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    output = ROOT / args.output
    for name in args.backend or ['deep_ens','gpytorch','xgboost','catboost','lightgbm']:
        start = time.monotonic()
        try:
            r = run_deep_ensemble(torch) if name == 'deep_ens' else run_gp(torch) if name == 'gpytorch' else run_tree(name, torch)
        except Exception as exc:
            r = dict(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        r['elapsed_seconds'] = time.monotonic() - start
        report['backends'][name] = r
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(name, r['status'], r.get('error',''), flush=True)
        torch.cuda.empty_cache()
    stop.set()
    thread.join(timeout=5)
    report['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
