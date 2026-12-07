"""Capture actual host and installed package evidence after environment setup."""
from datetime import datetime, timezone
import importlib.metadata as meta
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def cmd(argv):
    try:
        p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=20)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except Exception as exc:
        return {'error': str(exc)}


def main():
    import torch
    distributions = ['torch','numpy','pandas','scikit-learn','xgboost','lightgbm','catboost',
                     'gpytorch','pymoo','optuna','shap','matplotlib','seaborn','umap-learn',
                     'pyyaml','joblib','statsmodels','requests','pyarrow','openpyxl','xlrd']
    versions = {}
    for package in distributions:
        try: versions[package] = meta.version(package)
        except meta.PackageNotFoundError: versions[package] = None
    d = dict(captured_at_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
        executable=sys.executable, platform=platform.platform(),
        cuda_available=torch.cuda.is_available(), cuda_runtime=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        package_versions=versions, nvidia_smi=cmd(['nvidia-smi']),
        git_commit=cmd(['git','rev-parse','HEAD']), pip_check=cmd([sys.executable,'-m','pip','check']))
    (ROOT / 'results/environment.json').write_text(json.dumps(d, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
