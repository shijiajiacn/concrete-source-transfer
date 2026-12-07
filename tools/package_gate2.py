"""Package reviewable research artifacts; omit SDKs, wheels and copyrighted reference PDFs."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs')
OUT.mkdir(parents=True,exist_ok=True)
exports={
    'reports/gate_2.md':'Gate2_数据审计与实验方案.md',
    'figures/Fig2_data_overview.pdf':'Fig2_data_overview.pdf',
    'figures/Fig2_data_overview.png':'Fig2_data_overview.png',
    'prereg.md':'预注册方案.md',
    'TASKBOOK_Codex.md':'任务书_执行版本.md',
    'results/p2_dataset_summary.csv':'数据集汇总.csv',
    'results/p2_feature_summary.csv':'特征统计.csv'}
for src,name in exports.items():shutil.copyfile(ROOT/src,OUT/name)
files=[]
for top in ['tools','src','configs','data/raw','data/processed','figures','paper','reports']:
    for p in (ROOT/top).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.sock','.pyc']:
            files.append(p)
files.extend(p for p in (ROOT/'results').glob('*.json') if p.name not in ['reference_verification.json','gate_2_package_manifest.json'])
files.extend((ROOT/'results').glob('*.csv'))
files.extend(ROOT/p for p in ['README.md','AGENTS.md','TASKBOOK_Codex.md','prereg.md','.gitignore',
                             'env/requirements.lock.txt','env/prereg_registered_body.txt','env/cuda_redistrib_metadata.json'])
files=sorted(set(files))
manifest=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
meta={'created_at_utc':datetime.now(timezone.utc).isoformat(),'files':manifest,
      'excluded':'Large software SDKs, wheel/cache directories, reference PDFs, raw registry abstract caches, and Git internals are not packaged.'}
(ROOT/'results/gate_2_package_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
destination=OUT/'concrete-cp_Gate2.zip'
with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,Path('concrete-cp')/p.relative_to(ROOT))
    z.write(ROOT/'results/gate_2_package_manifest.json','concrete-cp/results/gate_2_package_manifest.json')
print(destination)
