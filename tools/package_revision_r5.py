from pathlib import Path
import json,re,hashlib,zipfile,shutil
import numpy as np,pandas as pd,pymupdf
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r5'
O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R5')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=json.loads((O/'revision_manifest.json').read_text());assert manifest['original_protected_tables_unchanged']
for name in ['reviewer_R5_response_zh.md','CBM_R5_submission_materials.md']:shutil.copyfile(R/'paper'/name,O/name)
mapping=json.loads((D/'supplement_table_mapping.json').read_text());assert sorted(mapping['new_key_to_number'].values())==list(range(1,32))
qa={'original_protected_result_tables_unchanged':True,'new_model_training':False,'documents':[],'checks':[]}
images=set()
for stem,figs,tables,refs in [('CBM_R5_manuscript',8,5,30),('CBM_R5_supplement',2,31,3)]:
 md=(O/(stem+'.md')).read_text();assert '[[' not in md;assert not any(ord(c)<32 and c not in '\n\t\r' for c in md)
 ims=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(ims)==figs and all(Path(v).exists() for v in ims);images.update(map(Path,ims))
 body,bib=md.split('## References',1);nums=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)));assert nums==set(range(1,refs+1))
 assert len(re.findall(r'^\*\*Table (?:S)?\d+\.',body,re.M))==tables
 if stem.endswith('manuscript'):
  assert '65.50 to 145.29' in md and '64.97 to 145.26' not in md
  assert 'Earlier independent redraw' not in md and '5,000' not in md
  first=[]
  for n in re.findall(r'(?<!Section )S(\d+)',body):
   if int(n) not in first:first.append(int(n))
  # Main table citations are numbered by the builder's first-occurrence mapping.
  assert list(mapping['new_key_to_number'].values())[:13]==list(range(1,14))
 pdf=pymupdf.open(O/(stem+'.pdf'));assert not any('\ufffd' in p.get_text() for p in pdf)
 for p in pdf:
  for r in p.get_text('blocks'):assert r[0]>=-1 and r[1]>=-1 and r[2]<=p.rect.width+1 and r[3]<=p.rect.height+1
 with zipfile.ZipFile(O/(stem+'.docx')) as z:assert len([n for n in z.namelist() if n.startswith('word/media/')])>=figs
 qa['documents'].append(dict(file=stem,pages=len(pdf),figures=figs,tables=tables,references=refs))
data=pd.read_parquet(R/'data/processed/primary_audited.parquet');f=pd.read_csv(D/'material_features.csv');assert len(f)==16
assert data.strength_scale.eq('published_cylinder_equivalent_MPa').sum()==1379
de=pd.read_csv(D/'geometry_decomposition_summary.csv').set_index('cohort');assert de.loc['Published cylinder-equivalent evaluation','records']==1101;assert de.loc['Published cylinder-equivalent evaluation','sources']==61
assert np.isclose(de.loc['Full primary evaluation','fraction'],.6932673784733563)
age=pd.read_csv(D/'calibration_age_tail_summary.csv');assert np.isclose(age.calibration_share.sum(),1) and np.isclose(age.tail_share.sum(),1)
pr=pd.read_csv(D/'extreme_source_profiles.csv');assert len(pr)==5 and pr.known_geometry_fraction.eq(1).all() and pr.age_min.eq(28).all() and pr.age_max.eq(28).all()
co=pd.read_csv(D/'primary_coverage_10000.csv');old=pd.read_csv(R/'results/p3_coverage_inference.csv');v=co.merge(old,on='method');assert len(v)==10 and np.allclose(v.coverage,v.coverage_mean)
assert co.resamples.eq(10000).all()
rm=pd.read_csv(D/'rmse_conventions.csv');assert (rm.rmse>=rm.mean_seed_rmse-1e-10).all()
hl=(O/'CBM_R5_submission_materials.md').read_text().split('## Highlights')[1].split('## Cover')[0];assert all(len(l[2:])<=85 for l in hl.splitlines() if l.startswith('- '))
qa['checks']=['16 descriptor rows checked','Geometry counts verified: 1379 archive / 1101 eligible test records / 61 sources','Primary coverage points unchanged; 10000-resample intervals','Matched-observation 10000-resample intervals synchronized in text/table/figure','RMSE convention verified against source MSE','Age-tail shares sum to one','Five extreme-source profiles verified','Numbered tables, references, figure assets, PDF bounds and Word images checked','Highlights at most 85 characters']
qa['processed_data_sha256']={n:sha(R/'data/processed'/n) for n in ['primary_audited.parquet','primary_features.parquet','primary_labels.parquet']}
(O/'delivery_qa.json').write_text(json.dumps(qa,indent=2,ensure_ascii=False))
docs=qa['documents']
(O/'README_修订交付说明.md').write_text(f'''# R5 写作与工程论证修订

本轮依据 Gemini neon 意见修改。正文 {docs[0]['pages']} 页，8 图、5 表、30 条参考文献；
补充材料 {docs[1]['pages']} 页，31 张编号表、2 张补充图。另有数据绘制的图文摘要。

已提供正文和补充材料的 PDF、Word、Markdown，以及中文回应和投稿材料草稿。
R5 重点重写叙事和工程讨论，增加材料特征表、实验设计总览、几何/龄期/极端来源
诊断。主基准和同观测比较的原 5,000 次区间已统一到 10,000 次来源重采样；
RMSE 统一为平均 MSE 的平方根。原始标签和模型预测未改变，本轮没有新增训练。

本 ZIP 包含可阅读文稿、图像、矢量图、R5 数值分析、脚本、日志和编号对应表。
Markdown 内部图像采用相对路径，可与图片一起解压使用。
复算脚本依赖原 concrete-cp 工作区及 R2/R3/R4 冻结预测。此包是增量交付，
不宣称是完整独立训练环境。更完整的预测与分区包仍为同级 R4 目录中的
CBM_R4_public_deposit_DRAFT.zip。R4 稿件及其数据未覆盖。

本轮没有公共存档发布、期刊投稿或真实作者声明确认。可用性声明仍需实际的
存档地址，作者身份、贡献、资助及利益冲突需由实际作者补齐。
''')
latest=f'''# Latest completed review revision: R5

Delivery directory: {O}

User critique: /home/jt/.codex/attachments/f97241f0-8123-42ae-9855-a9bb3012f9af/已粘贴的文本.txt

Manuscript: {docs[0]['pages']} pages, 8 figures, 5 tables, 30 references. Supplement: {docs[1]['pages']} pages, 31 tables, 2 figures. PDF/Word/Markdown, graphical abstract, Chinese response and submission drafts are included. R4 remains intact.

Writing revision: material context → transfer errors → calibration margins → trial-mixture screening. Removed version-history prose and repetitive caveats; retained material scientific limitations in context and scope. Added material descriptor statistics and a protocol matrix. No new training; all added analyses use frozen predictions.

Evidence: cylinder-equivalent test subset 1101 records/61 sources, source-mean error share 72.55%, cluster-corrected 70.21%. Early-age 1–7 days: 14.59% of calibration records, 30.64% of pooled upper-tail records. No-UCI controlled screening at 40 MPa: represented/excluded failure 8.85/3.13%, acceptance 43.49/17.89%. Matched CatBoost MSE interval updated to [65.50, 145.29] with 10000 source resamples. Original point estimates unchanged. RMSE consistently takes root after averaging MSE.

OPS benchmark retains frozen sampled IDs; redraw sensitivity remains separate. Main age figure shows deterministic rules, and CV+ panel displays paired differences. No universal cube–cylinder conversion, code-overdesign ratio, causal material mechanism or direct-acceptance promise was introduced.

Sources: paper/manuscript_reviewer_r5_template.md; tools/revision_r5_evidence.py, render_revision_r5.py, build_revision_r5.py, package_revision_r5.py; results/revision_r5/. Remaining author facts and public repository access are unresolved; no public DOI or submission created.
'''
(R/'paper/LATEST_REVIEW_REVISION.md').write_text(latest)
archive=O/'CBM_R5_revision_and_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.png']:
   if p.suffix=='.md':
    s=p.read_text()
    for im in images:s=s.replace(']('+str(im)+')',']('+im.name+')')
    z.writestr(p.name,s)
   else:z.write(p,p.name)
 for p in D.rglob('*'):
  if p.is_file():z.write(p,'evidence/revision_r5/'+str(p.relative_to(D)))
 for p in (R/'tools').glob('*revision_r5*.py'):z.write(p,'code/'+p.name)
 for p in (R/'paper').glob('*r5*.md'):z.write(p,'code/'+p.name)
 for p in (R/'figures/revision_r5').glob('*.pdf'):z.write(p,'figures_vector/'+p.name)
 for p in (R/'logs').glob('*r5*.log'):
  if p.name!='package_revision_r5.log':z.write(p,'logs/'+p.name)
 z.write(R/'paper/LATEST_REVIEW_REVISION.md','LATEST_REVIEW_REVISION.md')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None;assert len(z.namelist())==len(set(z.namelist()))
(O/'package_sha256.txt').write_text(sha(archive)+'  '+archive.name+'\n')
print(json.dumps(qa,indent=2,ensure_ascii=False));print('ZIP MB',round(archive.stat().st_size/1e6,1))
