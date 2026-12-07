"""Test actual CUDA math and autograd; CPU fallback is never a passing result."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=Path('concrete-cp/results/gpu_smoke_test.json'))
    args = parser.parse_args()
    report = {'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'python': sys.version, 'executable': sys.executable, 'status': 'failed'}
    start = time.monotonic()
    try:
        import torch
        report['torch_version'] = torch.__version__
        report['torch_compiled_cuda'] = torch.version.cuda
        report['cuda_available'] = torch.cuda.is_available()
        if not report['cuda_available']:
            raise RuntimeError('CUDA unavailable; GPU computation was not run.')
        props = torch.cuda.get_device_properties(0)
        report['gpu_name'] = props.name
        report['gpu_memory_bytes'] = props.total_memory
        report['compute_capability'] = list(torch.cuda.get_device_capability(0))
        # Compare genuine random matrix multiplication with an independent CPU result.
        gen = torch.Generator(device='cpu').manual_seed(20261104)
        a = torch.randn(256, 256, dtype=torch.float64, generator=gen)
        b = torch.randn(256, 256, dtype=torch.float64, generator=gen)
        expected = a @ b
        actual = a.cuda() @ b.cuda()
        torch.cuda.synchronize()
        report['matmul_device'] = str(actual.device)
        report['matmul_max_abs_error'] = (actual.cpu() - expected).abs().max().item()
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-9, atol=1e-9)
        report['matmul_passed'] = True
        # Analytic gradient verifies that the backward CUDA path actually executes.
        x = torch.arange(1, 65, device='cuda', dtype=torch.float32, requires_grad=True)
        x.square().sum().backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(x.grad, 2 * x.detach(), rtol=0, atol=0)
        report['backward_device'] = str(x.grad.device)
        report['backward_passed'] = True
        # Synthetic linear learning checks optimizer updates. This is not a research experiment.
        torch.manual_seed(20261104)
        model = torch.nn.Linear(8, 1).cuda()
        features = torch.randn(256, 8, device='cuda')
        labels = features.sum(dim=1, keepdim=True)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        before = torch.nn.functional.mse_loss(model(features), labels).item()
        for _ in range(30):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(features), labels)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        after = torch.nn.functional.mse_loss(model(features), labels).item()
        if not (0 <= after < before):
            raise RuntimeError('Synthetic training failed to reduce loss.')
        report['training_steps'] = 30
        report['training_initial_loss'] = before
        report['training_final_loss'] = after
        report['training_device'] = str(next(model.parameters()).device)
        report['synthetic_training_passed'] = True
        report['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
        p = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
        report['nvidia_smi'] = {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
        report['status'] = 'passed'
    except Exception as exc:
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
    report['elapsed_seconds'] = time.monotonic() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
