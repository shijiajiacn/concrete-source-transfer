"""Validate R4 evidence and prepare local delivery/deposit archives; no upload."""
from pathlib import Path
import re, json, hashlib, zipfile, shutil
import numpy as np
import pandas as pd
import pymupdf

R=Path(__file__).resolve().parents[1]
D=R/'results/revision_r4'
O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R4')

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

for name in ['reviewer_R4_response_zh.md','CBM_R4_submission_materials.md']:
 shutil.copyfile(R/'paper'/name,O/name)
for name in ['figure_source_key.csv','controlled_source_key.csv']:
 shutil.copyfile(O.parent/'SCI_CBM_review_R2'/name,O/name)

x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id')
y=pd.read_parquet(R/'data/processed/primary_labels.parquet').set_index('record_id').strength_mpa
plans=sorted((D/'depth').glob('*/plan.json'));assert len(plans)==315
test_ids=set();sources=set();nfits=0
for p in plans:
 q=json.loads(p.read_text());original=json.loads((R/'results/revision_r2/controlled'/p.parent.name/'plan.json').read_text())
 assert q==original
 F=x.loc[q['fit_ids']];A=x.loc[q['groups']['A']];B=x.loc[q['groups']['B']];T=x.loc[q['groups']['T']]
 assert len(A)==len(B)
 assert set(A.source_block)<=set(F.source_block)
 assert set(F.source_block).isdisjoint(set(B.source_block)|set(T.source_block))
 assert set(B.source_block).isdisjoint(set(T.source_block))
 groups=[F,A,B,T]
 for j,g in enumerate(groups):
  for h in groups[j+1:]:assert set(g.mix_id).isdisjoint(set(h.mix_id))
 for depth in [2,6]:
  d=pd.read_parquet(p.parent/f'depth{depth}.parquet');assert np.isfinite(d.mu).all()
  for role,ids in q['groups'].items():
   v=d[d.role==role];assert v.record_id.tolist()==ids
   assert np.array_equal(v.y.to_numpy(),y.loc[ids].to_numpy())
  nfits+=1
 test_ids.update(T.index);sources.add(q['source'])
assert nfits==630 and len(sources)==63 and len(test_ids)==2457
assert x.loc[sorted(test_ids)].age_d.eq(28).sum()==1590
op=pd.read_csv(D/'operating_summary.csv')
assert (op.failure.dropna()<=op.loc[op.failure.notna(),'noncoverage']+1e-12).all()
dep=pd.read_csv(D/'depth_summary.csv').set_index('depth')
old=json.loads((R/'results/revision_r2/summary.json').read_text())['controlled_xgb']
assert np.isclose(dep.loc[4,'coverage_difference'],old['coverage']['mean'])
assert np.isclose(dep.loc[4,'coverage_lo'],old['coverage']['lo'])
assert np.isclose(dep.loc[4,'coverage_hi'],old['coverage']['hi'])

qa={'new_gpu_fits':nfits,'reused_depth4_fits':315,'gpu':json.loads((D/'depth_protocol.json').read_text())['gpu'],
    'all_partitions_equal_to_frozen_R2':True,'all_mixture_role_checks_passed':True,
    'all_new_prediction_labels_equal_original_labels':True,'evaluation_sources':63,
    'evaluation_records':2457,'evaluation_records_28_days':1590,
    'depth4_coverage_and_interval_reproduce_R2':True,'accepted_failure_le_noncoverage':True,'documents':[]}
images=set()
for stem,expected,nt,nref in [('CBM_R4_manuscript',8,4,29),('CBM_R4_supplement',7,31,7)]:
 md=(O/(stem+'.md')).read_text();assert '[[' not in md
 ims=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(ims)==expected and all(Path(v).exists() for v in ims);images.update(map(Path,ims))
 pdf=pymupdf.open(O/(stem+'.pdf'));assert not any('\ufffd' in p.get_text() for p in pdf)
 for page in pdf:
  for b in page.get_text('blocks'):assert b[0]>=-1 and b[1]>=-1 and b[2]<=page.rect.width+1 and b[3]<=page.rect.height+1
 with zipfile.ZipFile(O/(stem+'.docx')) as z:assert len([p for p in z.namelist() if p.startswith('word/media/')])>=expected
 body,bib=md.split('## References',1)
 refs=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)));assert refs==set(range(1,nref+1))
 assert len(re.findall(r'^\*\*Table (?:S)?\d+\.',body,re.M))==nt
 assert 'Publisher link' not in bib and 'et al..' not in bib
 qa['documents'].append(dict(file=stem,pages=len(pdf),figures=expected,tables=nt,references=nref))
high=(O/'CBM_R4_submission_materials.md').read_text().split('## Highlights')[1].split('## Cover')[0]
assert all(len(line[2:])<=85 for line in high.splitlines() if line.startswith('- '))
assert json.loads((O/'revision_manifest.json').read_text())['original_protected_tables_unchanged']
(O/'delivery_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))

deposit=O/'public_deposit_draft';deposit.mkdir(exist_ok=True)
meta={'title':(O/'CBM_R4_manuscript.md').read_text().splitlines()[0].lstrip('# '),
 'version':'R4','date':'2026-11-21','status':'LOCAL DRAFT; NOT PUBLISHED',
 'creators':[],'license':None,'doi':None,'public_url':None,
 'description':'Frozen prediction evidence and analysis code for calibration origin, source-held coverage and 28-day concrete screening.',
 'pending_facts':['Actual authors and affiliations','Author-approved licensing and upstream redistribution review','Repository account and release decision'],
 'upstream_identifiers':['https://doi.org/10.24432/C5PK67','https://doi.org/10.17632/npwgdyy4np.2'],
 'repository_revision':'108811e842afcd1782c16eccb55eaf034942f7dd'}
(deposit/'metadata_draft.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
aud=pd.read_parquet(R/'data/processed/primary_audited.parquet')
aud[['record_id','dataset_id','source_original','source_id','source_block','mix_id','origin_record_ids','origin_datasets','duplicate_n','reference']].to_csv(deposit/'record_source_mixture_mapping.csv',index=False)
(deposit/'README.md').write_text('''# Local research-deposit draft: R4

This is a prepared local archive, not a public deposit. No DOI has been issued.
Metadata creators and license are intentionally empty pending actual author facts.

## Contents and scope

`workspace/` preserves project-relative paths. Included are processed data with provenance,
source/mixture mappings, all R2/R3/R4 revision evidence, primary source-held XGBoost and
LightGBM frozen predictions and plans, top-level result summaries, source code, analysis
and build scripts, environment requirement files, and R4 manuscript sources/figures.
`documents/` contains the delivered PDFs, Word and Markdown files and linked raster figures.
`file_manifest.csv` records the SHA-256 and size of every included payload file.

This supports inspection and recomputation of the R4 controlled-depth, Gaussian,
screening and coupled-source-count analyses. It is not the complete historical training
environment: original model-search trial logs, all GP/neural caches, and raw downloaded
data archives are omitted. Some legacy benchmark/figure scripts need those omitted caches.
Existing R2/R3 figure assets and their reported results are retained for document rebuilds.

## Recompute R4 analyses

Restore `workspace/` as the project directory and install the recorded requirements in a
virtual environment. The recorded environment used Ubuntu/WSL2 and an RTX 3090. Run
`revision_r4_analysis.py`, `revision_r4_depth_summary.py`, and `revision_r4_coupled.py`
from `tools/` with the project environment's Python. These use frozen predictions and
do not require retraining. The optional `revision_r4_depth.py` checks CUDA and resumes
missing depth-2/6 fits; move existing depth prediction files aside only if deliberately
retraining. Long GPU runs should use tmux. Depth 4 remains the R2 fixed comparator.

The document-build scripts currently contain the original delivery path. Set that output
path for another machine before building; the PDF/Word/font requirements are recorded in
the included environment files. Public release is not performed by any packaging command.

## Provenance, rights and release

The manuscript cites UCI DOI 10.24432/C5PK67, Mendeley Data v2 DOI
10.17632/npwgdyy4np.2, and the pinned SustainableConcrete repository revision.
Record-level mappings retain upstream attribution. Upstream dataset/repository terms
must be checked and preserved before redistribution. No blanket license is assigned here
to third-party data or to the authors' work. Do not upload a private author declaration.
Complete creator details, licensing and the actual repository metadata, then replace the
manuscript's pending availability statement with the real released identifier.
''')

payload={}
def add(p,name):
 if p.is_file():payload[name]=p
for p in deposit.iterdir():
 if p.name!='file_manifest.csv':add(p,p.name)
for p in O.iterdir():
 if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.csv','.png']:add(p,'documents/'+p.name)
for base in ['data/processed','src','tools','figures/revision_r1','figures/revision_r2','figures/revision_r3','figures/revision_r4','figures/illustrated','figures/revision_r1_supp']:
 for p in (R/base).rglob('*'):
  if p.is_file() and '__pycache__' not in str(p) and p.suffix not in ['.pyc']:add(p,'workspace/'+str(p.relative_to(R)))
for name in ['requirements.lock.txt','pdf_preview_requirements.txt','cuda_redistrib_metadata.json']:
 p=R/'env'/name;add(p,'workspace/'+str(p.relative_to(R)))
for base in ['results/revision_r1','results/revision_r2','results/revision_r3','results/revision_r4']:
 for p in (R/base).rglob('*'):
  if p.is_file():add(p,'workspace/'+str(p.relative_to(R)))
for p in (R/'results').iterdir():
 if p.is_file() and p.suffix in ['.csv','.json','.parquet']:add(p,'workspace/'+str(p.relative_to(R)))
for part in (R/'results/p3').glob('loso_*'):
 for rel in ['plan.json','bundle_frozen.json','xgb/predictions.parquet','xgb/chosen_parameters.json','lgbm/predictions.parquet','lgbm/chosen_parameters.json']:
  p=part/rel;add(p,'workspace/'+str(p.relative_to(R)))
for p in (R/'paper').glob('*.md'):add(p,'workspace/'+str(p.relative_to(R)))
for p in (R/'logs').glob('*r4*.log'):
 if p.name!='package_revision_r4.log':add(p,'workspace/'+str(p.relative_to(R)))
def relative_md(p):
 s=p.read_text()
 for im in images:s=s.replace(']('+str(im)+')',']('+im.name+')')
 return s.encode('utf-8')
entries=[]
for name,p in sorted(payload.items()):
 if name.startswith('documents/') and p.suffix=='.md':
  raw=relative_md(p);entries.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
 else:entries.append(dict(path=name,bytes=p.stat().st_size,sha256=sha(p)))
manifest=pd.DataFrame(entries)
manifest.to_csv(deposit/'file_manifest.csv',index=False)
archive=O/'CBM_R4_public_deposit_DRAFT.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for name,p in sorted(payload.items()):
  if name.startswith('documents/') and p.suffix=='.md':
   z.writestr(name,relative_md(p))
  else:z.write(p,name)
 z.write(deposit/'file_manifest.csv','file_manifest.csv')
print('Deposit MB',round(archive.stat().st_size/1e6,1),flush=True)

(O/'README_修订交付说明.md').write_text('''# CBM 第四轮修订 R4

本轮已完成 630 次新增 RTX 3090 拟合，复用 315 组深度 4 预测。
正文 18 页、8 图、4 表；补充材料 39 页、7 图、31 张编号表。
原始数据及既有 R3 交付保留。中文逐条回应记录采纳意见、纠正判断和实际结果。

主文和补充材料各提供 PDF、Word、Markdown。正文图表使用数据绘图和矢量 PDF。
Markdown 文件与附带图片放在一起可显示图像；ZIP 内已改为相对图片链接。

`CBM_R4_revision_and_evidence.zip` 是本轮增量交付：文稿、回应、投稿草稿、图表、
630 个新拟合预测、分析结果、脚本和日志。它依赖先前 R2/R3 证据，不是完整环境。

`CBM_R4_public_deposit_DRAFT.zip` 是单独准备的本地研究存档草案，包含处理数据、
来源/混合物映射、R2/R3/R4 证据、主要来源留出的 XGBoost/LightGBM 预测和分区、
脚本与逐文件哈希。内部 README 说明复算范围与未包含的历史缓存。
没有对外发布，没有 DOI。真实作者、许可和存档账户仍待作者提供。

`CBM_R4_submission_materials.md` 提供 Highlights、投稿信及作者声明草稿。
作者身份、贡献、资助、利益冲突和最终人工核查状态不作推定。
所有新增计算已结束，不再有本轮 GPU 训练等待完成。
''')
inc=O/'CBM_R4_revision_and_evidence.zip'
with zipfile.ZipFile(inc,'w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.csv','.png']:
   if p.suffix=='.md':
    s=p.read_text()
    for im in images:s=s.replace(']('+str(im)+')',']('+im.name+')')
    z.writestr(p.name,s)
   else:z.write(p,p.name)
 for p in D.rglob('*'):
  if p.is_file():z.write(p,'evidence/revision_r4/'+str(p.relative_to(D)))
 for p in (R/'tools').glob('*revision_r4*.py'):z.write(p,'code/'+p.name)
 for p in (R/'paper').glob('*r4*.md'):z.write(p,'code/'+p.name)
 for p in (R/'figures/revision_r4').glob('R4_Fig*.pdf'):z.write(p,'figures_vector/'+p.name)
 for p in (R/'logs').glob('*r4*.log'):
  if p.name!='package_revision_r4.log':z.write(p,'logs/'+p.name)
 for p in deposit.iterdir():z.write(p,'deposit_preparation/'+p.name)
for p in [archive,inc]:
 with zipfile.ZipFile(p) as z:assert z.testzip() is None
(O/'package_sha256.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in [inc,archive]))
print(json.dumps(qa,ensure_ascii=False,indent=2));print('Incremental ZIP MB',round(inc.stat().st_size/1e6,1),flush=True)
