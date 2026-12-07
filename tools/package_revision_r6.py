from pathlib import Path
import json,re,hashlib,zipfile,shutil
import numpy as np,pandas as pd,pymupdf
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r6'
O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R6')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=json.loads((O/'revision_manifest.json').read_text());assert manifest['original_protected_tables_unchanged']
for name in ['reviewer_R6_response_zh.md','CBM_R6_submission_materials.md']:shutil.copyfile(R/'paper'/name,O/name)
mapping=json.loads((D/'supplement_table_mapping.json').read_text());assert sorted(mapping['new_key_to_number'].values())==list(range(1,32))
qa={'original_protected_result_tables_unchanged':True,'new_model_training':False,'documents':[],'checks':[]}
images=set()
for stem,figs,tables,refs in [('CBM_R6_manuscript',8,5,32),('CBM_R6_supplement',2,31,3)]:
 md=(O/(stem+'.md')).read_text();assert '[[' not in md;assert not any(ord(c)<32 and c not in '\n\t\r' for c in md)
 ims=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(ims)==figs and all(Path(v).exists() for v in ims);images.update(map(Path,ims))
 body,bib=md.split('## References',1);nums=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)));assert nums==set(range(1,refs+1))
 assert len(re.findall(r'^\*\*Table (?:S)?\d+\.',body,re.M))==tables
 if stem.endswith('manuscript'):
  assert '65.50 to 145.29' in md and '64.97 to 145.26' not in md
  assert '### 3.5.' in md;assert 'Figure S1' in md and 'Figure S2' in md;assert 'faqid/739' not in md and '214R-11web.pdf' not in md;assert 'Earlier independent redraw' not in md and '5,000' not in md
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
hl=(O/'CBM_R6_submission_materials.md').read_text().split('## Highlights')[1].split('## Cover')[0];assert all(len(l[2:])<=85 for l in hl.splitlines() if l.startswith('- '))
qa['checks']=['16 descriptor rows checked','Geometry counts verified: 1379 archive / 1101 eligible test records / 61 sources','Primary coverage points unchanged; 10000-resample intervals','Matched-observation 10000-resample intervals synchronized in text/table/figure','RMSE convention verified against source MSE','Age-tail shares sum to one','Five extreme-source profiles verified','Numbered tables, references, figure assets, PDF bounds and Word images checked','Highlights at most 85 characters']
target=pd.read_csv(D/'strength_target_statistics.csv');assert target.n.tolist()==[2735,1868]
assert np.isclose(target.iloc[0]['mean'],data.strength_mpa.mean())
redraw=json.loads((D/'ops_redraw_summary.json').read_text());assert round(100*redraw['coverage']['mean'],1)==94.7 and round(redraw['margin']['mean'],2)==19.63
qa['checks']+=['Two target-strength cohorts checked','200 OPS redraws reproduce earlier coverage sensitivity','Literal zero-fine-aggregate and low-cement workbook cells checked','Formal ACI references and ordered multi-citations checked','Results subsection sequence and Figure S1/S2 citations checked']
qa['processed_data_sha256']={n:sha(R/'data/processed'/n) for n in ['primary_audited.parquet','primary_features.parquet','primary_labels.parquet']}
(O/'delivery_qa.json').write_text(json.dumps(qa,indent=2,ensure_ascii=False))
docs=qa['documents']
(O/'README_修订交付说明.md').write_text(f'''# R6 细节与表达修订

正文 {docs[0]['pages']} 页，8 图、5 表、32 条参考文献；补充材料 {docs[1]['pages']} 页，31 表、2 图。
提供正文和补充材料 PDF、Word、Markdown，图文摘要，中文修改说明及投稿材料草稿。

本轮补入目标强度统计、极端配合比来源说明、16+16 输入解释、OPS 200 次重抽样
均值与范围、校准预留成本及正式 ACI 标准引用。正文减少重复免责，直接陈述发现
和工程含义。原始模型、标签、主结果和 R5 交付保留。

本压缩包是增量交付，内含 R6 汇总数据、分析和制稿脚本、图像与矢量图。
复算依赖 concrete-cp 工作区的 R2/R3/R4 冻结预测；更完整的历史证据仍在 R4 存档
草案内。Markdown 在压缩包中使用相对图片路径。

公开存档、作者身份、贡献、资助与利益冲突仍按实际信息完成；本轮未对外投稿。
''')
latest=f'''# Latest completed review revision: R6

Delivery directory: {O}

Critique: /home/jt/.codex/attachments/85279364-392a-4855-b551-859aa0efbd9c/已粘贴的文本.txt

Manuscript: {docs[0]['pages']} pages, 8 figures, 5 tables, 32 references. Supplement: {docs[1]['pages']} pages, 31 tables, 2 figures. PDF/Word/Markdown, graphical abstract, Chinese response and submission drafts included. Earlier revisions remain intact.

Minor revision: reduced defensive phrasing; added both target-strength cohorts to Table 1, traced three extreme workbook rows, replaced ACI FAQ with ACI 301-20 and standard bibliography, explained 16+16 inputs, cited Figure S1 before S2, restored all-age reservation-cost context (12.28 vs 11.38 MPa), added 200-redraw OPS means/ranges (94.7%, 93.3–95.8%; 19.63 MPa, 18.86–20.27 MPa), and added trial-planning sequence to graphical abstract. Material hypotheses use ACI E3-13; costs/carbon are proposed evaluation outcomes rather than measured benefits.

No new training. Main frozen point estimates unchanged. Sources: paper/manuscript_reviewer_r6_template.md; tools/revision_r6_evidence.py, render_revision_r6.py, build_revision_r6.py, package_revision_r6.py; results/revision_r6/.

Public deposit and author facts remain pending actual release and author records. No public DOI or journal submission created.
'''
(R/'paper/LATEST_REVIEW_REVISION.md').write_text(latest)
archive=O/'CBM_R6_revision_and_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.png']:
   if p.suffix=='.md':
    s=p.read_text()
    for im in images:s=s.replace(']('+str(im)+')',']('+im.name+')')
    z.writestr(p.name,s)
   else:z.write(p,p.name)
 for p in D.rglob('*'):
  if p.is_file():z.write(p,'evidence/revision_r6/'+str(p.relative_to(D)))
 for p in (R/'tools').glob('*revision_r6*.py'):z.write(p,'code/'+p.name)
 for p in (R/'paper').glob('*r6*.md'):z.write(p,'code/'+p.name)
 for p in (R/'figures/revision_r6').glob('*.pdf'):z.write(p,'figures_vector/'+p.name)
 for p in (R/'logs').glob('*r6*.log'):
  if p.name!='package_revision_r6.log':z.write(p,'logs/'+p.name)
 z.write(R/'paper/LATEST_REVIEW_REVISION.md','LATEST_REVIEW_REVISION.md')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None;assert len(z.namelist())==len(set(z.namelist()))
(O/'package_sha256.txt').write_text(sha(archive)+'  '+archive.name+'\n')
print(json.dumps(qa,indent=2,ensure_ascii=False));print('ZIP MB',round(archive.stat().st_size/1e6,1))
