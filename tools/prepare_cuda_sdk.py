"""Assemble a local, checksum-verified NVIDIA compiler SDK for LightGBM CUDA builds."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'env/cuda-build'
SDK=WORK/'sdk'
WORK.mkdir(parents=True,exist_ok=True)
SDK.mkdir(parents=True,exist_ok=True)
meta=json.loads((ROOT/'env/cuda_redistrib_metadata.json').read_text())


def get(name):
    m=meta[name]['linux-x86_64'];url='https://developer.download.nvidia.com/compute/cuda/redist/'+m['relative_path']
    archive=WORK/Path(m['relative_path']).name
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=m['sha256']:
        with urlopen(url,timeout=60) as r,archive.open('wb') as f:shutil.copyfileobj(r,f)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==m['sha256']
    dest=WORK/name
    if not dest.exists():
        dest.mkdir()
        with tarfile.open(archive) as t:t.extractall(dest,filter='data')
    return name,next(p for p in dest.iterdir() if p.is_dir()),dict(url=url,sha256=m['sha256'],bytes=archive.stat().st_size)


with ThreadPoolExecutor(max_workers=3) as pool:parts=list(pool.map(get,['cuda_nvcc','cuda_cudart','cuda_cccl']))
manifest=[]
def merge_tree(source,dest):
    dest.mkdir(parents=True,exist_ok=True)
    for entry in source.iterdir():
        target=dest/entry.name
        if entry.is_symlink():
            if target.is_symlink() and target.readlink()==entry.readlink():continue
            if target.is_symlink():target.unlink()
            if target.exists():raise RuntimeError('Unexpected existing SDK path: '+str(target))
            target.symlink_to(entry.readlink())
        elif entry.is_dir():merge_tree(entry,target)
        else:shutil.copy2(entry,target)
for name,folder,m in parts:
    merge_tree(folder,SDK)
    manifest.append(dict(component=name,**m))
if not (SDK/'lib64').exists():(SDK/'lib64').symlink_to('lib',target_is_directory=True)
(ROOT/'results/cuda_sdk_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
assert (SDK/'bin/nvcc').exists()
print(SDK)
