from pathlib import Path
import re,json,zipfile,hashlib,shutil
import pandas as pd,numpy as np,pymupdf
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r3';O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R3')
cv=pd.read_csv(D/'crossfit_summary.csv').query('target==40').set_index('method');a=cv.loc['Fixed split pooled'];c=cv.loc['Source-fold CV+ pooled'];d=cv.loc['Source-fold CV+ OPS']
resp=(R/'paper/reviewer_R3_response_zh.md').read_text().replace('[[CV_RESPONSE]]',f'在相同 28 天校准和评价设定下，固定 split pooled 的 RMSE、覆盖和余量为 {a.rmse:.2f} MPa、{100*a.coverage:.2f}%、{a.margin:.2f} MPa；source-fold CV+ pooled 为 {c.rmse:.2f} MPa、{100*c.coverage:.2f}%、{c.margin:.2f} MPa。每来源抽样的 CV+ 覆盖 {100*d.coverage:.2f}%，余量 {d.margin:.2f} MPa。对应 40 MPa 接受率分别为 {100*a.acceptance:.2f}%、{100*c.acceptance:.2f}%、{100*d.acceptance:.2f}%，不能只看 RMSE 判断下界更好。')
assert '[[' not in resp;(O/'reviewer_R3_response_zh.md').write_text(resp);shutil.copyfile(R/'paper/CBM_R3_submission_materials.md',O/'CBM_R3_submission_materials.md')
for name in ['figure_source_key.csv','controlled_source_key.csv']:shutil.copyfile(O.parent/'SCI_CBM_review_R2'/name,O/name)
manifest=json.loads((O/'revision_manifest.json').read_text());docs=manifest['documents'];text=f'''# CBM 第三轮实质修订 R3

已完成本轮新增实验与稿件修订。主文 {docs[0]['pages']} 页、8 张图、4 张表；补充材料 {docs[1]['pages']} 页、7 张图、27 张表。R2 交付保留。

本轮新增 1,575 个来源交叉拟合和 315 个固定 split 对照拟合，均在 RTX 3090 上实际完成。新增等平均余量比较、28 天专用校准、比例残差尺度、接受集条件未覆盖关系和来源 CV+ 对照；未改动原始标签。主文围绕校准来源与名义覆盖、余量代价和筛选风险组织。

文件包括英文主文/补充材料 PDF、Word、Markdown，中文逐条回应，以及 Highlights、投稿信和作者声明草稿。Markdown 与图片一起保存可显示全部图；压缩包内采用相对图片路径。正文中的 8 张图均有矢量 PDF，数据绘制而非生成式图片。

## 本轮证据与复现

CBM_R3_revision_and_evidence.zip 保存本轮所有外层分区和折内成员、预测、记录级下界、来源汇总、脚本与图表。R2 的完整证据包仍位于同级 SCI_CBM_review_R2 目录。R3 包是增量证据包，不是包含整个历史模型缓存的独立运行环境。重新执行需 concrete-cp 工作区原有 data/、src/、results/p3、results/p3_supported、results/revision_r2 等依赖。

脚本顺序：revision_r3_crossfit.py 与 revision_r3_fixedsplit.py 完成训练；revision_r3_frozen.py 完成固定预测分析；revision_r3_cv_evaluate.py 生成交叉拟合评价；revision_r3_text.py、revision_r3_refs.py、render_revision_r3.py、render_revision_r3_sensitivity.py、build_revision_r3.py、package_revision_r3.py 完成文稿和交付。使用项目 .venv/bin/python；长 GPU 作业放在 tmux 并检查 CUDA。图像脚本依次运行，先生成原风险图，再交换风险/敏感性图编号。

## 投稿前仍需作者完成的事实

实际作者和机构、贡献、资助及利益冲突、最终人工核对、排他投稿承诺、公开数据代码位置与 DOI。已提供可填草稿，未虚构这些事实，也未提交或发布。新增实验全部为历史档案上的回顾分析，没有新增独立工厂或前瞻试配。修改提高了可审查性，不能保证直接录用。
''';(O/'README_修订交付说明.md').write_text(text)
# Check every fold, not merely a small sample.
x=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');nfold=0
for p in sorted((D/'crossfit').glob('*/plan.json')):
 sources=[]
 for j in range(5):
  q=json.loads((p.parent/f'fold{j}_plan.json').read_text());f=x.loc[q['fit_ids']];c=x.loc[q['cal_ids']];t=x.loc[q['test_ids']];assert set(f.source_block).isdisjoint(set(c.source_block)|set(t.source_block));assert set(f.mix_id).isdisjoint(set(c.mix_id)|set(t.mix_id));assert set(c.source_block).isdisjoint(set(t.source_block));sources+=q['fold_sources'];nfold+=1
 assert len(sources)==len(set(sources));assert set(sources)==set(json.loads(p.read_text())['calibration_sources'])
assert nfold==1575
for p in (D/'fixedsplit').glob('*/plan.json'):
 q=json.loads(p.read_text());f=x.loc[q['fit_ids']];c=x.loc[q['cal_ids']];t=x.loc[q['test_ids']];assert set(f.mix_id).isdisjoint(set(c.mix_id)|set(t.mix_id));assert set(f.source_block).isdisjoint(set(c.source_block)|set(t.source_block))
assert len(list((D/'fixedsplit').glob('*/plan.json')))==315
qa={'gpu_fits':1890,'fold_partition_and_mixture_checks':'passed for all 1575 folds and 315 split fits','documents':[]};images=set()
for stem,expected in [('CBM_R3_manuscript',8),('CBM_R3_supplement',7)]:
 md=(O/(stem+'.md')).read_text();assert '[[' not in md;ims=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(ims)==expected;assert all(Path(v).exists() for v in ims);images.update(map(Path,ims));pdf=pymupdf.open(O/(stem+'.pdf'));assert not any('\ufffd' in p.get_text() for p in pdf)
 with zipfile.ZipFile(O/(stem+'.docx')) as z:assert len([p for p in z.namelist() if p.startswith('word/media/')])>=expected
 body,bib=md.split('## References',1);refnums=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)));assert refnums==set(range(1,len(refnums)+1))
 assert not re.search(r'\[(?:Tamuly|Barber|LiuData|UCIData)',body)
 qa['documents'].append(dict(file=stem,pages=len(pdf),figures=expected,references=len(refnums),tables=len(re.findall(r'^\*\*Table (?:S)?\d+\.',body,re.M))))
(O/'delivery_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))
archive=O/'CBM_R3_revision_and_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in O.iterdir():
  if p.is_file() and p.suffix in ['.pdf','.docx','.md','.json','.csv']:
   if p.suffix=='.md':
    text=p.read_text()
    for im in images:text=text.replace(']('+str(im)+')',']('+im.name+')')
    z.writestr(p.name,text)
   else:z.write(p,p.name)
 for p in sorted(images):z.write(p,p.name)
 for p in D.rglob('*'):
  if p.is_file():z.write(p,'evidence/revision_r3/'+str(p.relative_to(D)))
 for p in (R/'tools').glob('*revision_r3*.py'):z.write(p,'code/'+p.name)
 for p in (R/'paper').glob('*r3*.md'):z.write(p,'code/'+p.name)
 for p in (R/'figures/revision_r3').glob('R3_Fig*.pdf'):z.write(p,'figures_vector/'+p.name)
 for name in ['revision_r3_crossfit.log','revision_r3_fixedsplit.log','revision_r3_frozen.log','revision_r3_cv_evaluate.log']:z.write(R/'logs'/name,'logs/'+name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(O/'package_sha256.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n');print(json.dumps(qa,ensure_ascii=False,indent=2));print('ZIP MB',round(archive.stat().st_size/1e6,1))
