from pathlib import Path
import json,zipfile,hashlib,re,shutil
import pandas as pd,numpy as np,pymupdf
R=Path(__file__).resolve().parents[1];D=R/'results/revision_r2';O=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/SCI_CBM_review_R2');S=json.loads((D/'summary.json').read_text())
x=S['controlled_xgb'];v=x['coverage'];m=x['margin'];u=S['no_uci_xgb'];uv=u['coverage'];cost=S['training_cost'];bg=pd.read_csv(D/'source_count_summary.csv').set_index(['S','method'])
text=(R/'paper/reviewer_R2_response_template_zh.md').read_text()
text=text.replace('[[CONTROLLED_RESULT]]',f'资格一致的 XGBoost 比较中，覆盖率由 **{100*x["within"]:.2f}% 提高到 {100*x["excluded"]:.2f}%**，配对差 **{v["mean"]:.2f} 个百分点（95% 区间 {v["lo"]:.2f}–{v["hi"]:.2f}）**，余量差 {m["mean"]:.2f} MPa。{v["positive"]} 个来源改善、{v["ties"]} 个持平、{v["negative"]} 个下降；其中 {x["ceiling_ties"]} 个持平来源的两种覆盖都为 100%。\n\n'+ '\n'.join(f'- {lab}：覆盖变化 {S["controlled_"+key]["coverage"]["mean"]:.2f} 个百分点，95% 区间 {S["controlled_"+key]["coverage"]["lo"]:.2f}–{S["controlled_"+key]["coverage"]["hi"]:.2f}。' for key,lab in [('cat','CatBoost'),('ridge_all','全特征 ridge'),('ridge_age_wb','龄期/水胶比 ridge')]))
text=text.replace('[[SOURCE_COUNT_RESULT]]','共同拟合下，19/29/39 个校准来源的 OPS 平均余量依次为 '+ '、'.join(f'{bg.loc[(n,"OPS (200-draw mean)"),"margin"]:.2f}' for n in [19,29,39])+' MPa；覆盖率依次为 '+'、'.join(f'{100*bg.loc[(n,"OPS (200-draw mean)"),"coverage"]:.2f}%' for n in [19,29,39])+'。所有来源和重复均保留，未按“预期余量应下降”筛选结果。')
text=text.replace('[[UCI_COST_RESULT]]',f'从拟合及两个校准池移除 UCI 后，62 个测试来源的覆盖由 {100*u["within"]:.2f}% 增至 {100*u["excluded"]:.2f}%，配对提升 {uv["mean"]:.2f} 个百分点（{uv["lo"]:.2f}–{uv["hi"]:.2f}）。\n\n固定 XGBoost 保留 19 个来源用于校准时，RMSE 为 {cost["with_cal_rmse"]:.2f} MPa；全部非测试来源用于拟合时为 {cost["all_fit_rmse"]:.2f} MPa。配对 MSE 差为 {cost["mse_difference"]["mean"]:.2f} MPa²（{cost["mse_difference"]["lo"]:.2f}–{cost["mse_difference"]["hi"]:.2f}）。这不与 20 次选参的原基准直接混为同一实验。')
assert '[[' not in text
for p in [R/'paper/reviewer_R2_response_zh.md',O/'reviewer_R2_response_zh.md']:p.write_text(text)
cover=f'''Dear Editor,

Please consider our manuscript, “Excluded-source calibration improves cross-source coverage of concrete strength lower bounds,” for publication in Construction and Building Materials.

The study examines strength bounds for application to experimental sources that supply no local strength observations during model development. A controlled comparison holds fitting data, predictor, calibration record count and source-eligibility rule fixed while changing calibration origin. Across 63 held-out sources, XGBoost coverage increases from {100*x['within']:.1f}% to {100*x['excluded']:.1f}% with excluded-source calibration, a paired improvement of {v['mean']:.2f} percentage points (95% source-bootstrap interval: {v['lo']:.2f}–{v['hi']:.2f}). Fixed CatBoost and ridge comparisons, source-count experiments and refitting after removal of the dominant UCI-linked block examine the scope of this finding.

The contribution is a controlled empirical assessment of cross-source reliability and its screening consequences. It extends Tamuly and Nava’s concrete conformal comparisons (2025) and Aldosari et al.’s mixture-grouped validation study (2026) by controlling calibration origin at the provenance-source level. It complements Wang et al.’s retrospective plant calibration study (2026) by examining transfer with no local strength labels. Screening 1,590 measured 28-day observations shows that near-nominal overall coverage can coexist with substantial failure among records accepted at a 50 MPa target. Coverage–margin and risk–acceptance curves identify the trade-offs relevant to selecting bounds for mixture screening.

The manuscript includes seven main figures and complete supplementary diagnostics. We believe these results will interest readers developing concrete databases, predictive strength models and decision rules for experimental mixture screening.

Sincerely,
[Corresponding author and affiliation]

Draft completion before submission: add actual contact details and truthful author-approval, originality/exclusive-submission, competing-interest, funding, data/code-publication and applicable AI-use statements. This letter has not been sent.
'''
for p in [R/'paper/CBM_R2_cover_letter_draft.md',O/'CBM_R2_cover_letter_draft.md']:p.write_text(cover)
shutil.copyfile(O.parent/'SCI_CBM_review_R1/figure_source_key.csv',O/'figure_source_key.csv')
control=pd.read_csv(D/'controlled_curves_by_source.csv').query('experiment=="controlled" and model=="xgb" and alpha==.05').groupby(['source','origin']).coverage.mean().unstack().sort_values('within').reset_index()
control.insert(0,'figure_source_index',range(len(control)));control.to_csv(O/'controlled_source_key.csv',index=False)
manifest=json.loads((O/'revision_manifest.json').read_text());docs={v['file']:v for v in manifest['documents']};gpu=sum(len(list((D/folder).glob('*/'+model+'.parquet'))) for folder,model in [('controlled','xgb'),('controlled','cat'),('no_uci','xgb'),('source_counts','xgb'),('all_fit','xgb'),('fixed_fit19','xgb')]);ridge=sum(len(list((D/folder).glob('*/ridge*.parquet'))) for folder in ['controlled','ridge_benchmark'])
readme=f'''# CBM 第二轮实质修订版 R2

本目录的英文稿替代 R1。主文 {docs['CBM_R2_manuscript']['pages']} 页，7 张图、5 张表；补充材料 {docs['CBM_R2_supplement']['pages']} 页，7 张图、20 张表。中文逐条说明区分完成内容、判断分歧与尚未完成的验证。

本轮新增 {gpu} 个 GPU 模型拟合、{ridge} 个 ridge 拟合。完成资格一致的四预测器 A/B 比较、训练/校准端 UCI 删除、共同拟合下 19/29/39 来源实验、保留校准来源的拟合代价、28 天风险–接受率曲线、点预测和 conformal-BH 基线、噪声修正及条件诊断。RTX 3090 训练任务和分析均已结束。R1 与原基准结果保留。

核心结果：资格一致的 XGBoost 覆盖率从 {100*x['within']:.2f}% 提高到 {100*x['excluded']:.2f}%，配对差 {v['mean']:.2f} 个百分点（{v['lo']:.2f}–{v['hi']:.2f}）。所有不利结果、稀疏接受和无穷下界情况保留。

## 文件

- CBM_R2_manuscript.pdf / .docx / .md：英文主文。
- CBM_R2_supplement.pdf / .docx / .md：英文补充材料。
- reviewer_R2_response_zh.md：中文逐条分析与回应。
- CBM_R2_cover_letter_draft.md：未发送的投稿信草稿。
- evidence/revision_r2/：逐分区预测、角色划分、统计汇总和文献元数据。
- evidence/revision_r1/：本轮引用的前轮分析表。
- figure_source_key.csv / controlled_source_key.csv：来源编号与出处映射。
- code/：本轮实验和构建脚本。
- figures_vector/：主图和补充图的矢量版本。

压缩包内 Markdown 图像路径为相对路径，与 PNG 一起解压可显示；本地输出目录使用绝对路径，方便直接预览。

证据包保留本轮预测和分区，但不是包含所有原始数据与基础模型缓存的独立软件发行包。复现依赖 concrete-cp 工作区的 data/、src/、原冻结结果及基础文档渲染脚本。使用 ../.venv/bin/python。建议顺序：revision_r2_train.py、revision_r2_selection_cost.py、revision_r2_frozen.py、revision_r2_levels.py；完成后运行 revision_r2_summarize.py、render_revision_r2.py、build_revision_r2.py、package_revision_r2.py。长 GPU 任务在 tmux 中运行，并在拟合前检查 CUDA 可用性。

## 投稿边界

没有新增独立前瞻性材料或生产验证，也未完成原始重复试件未平均标签分析。稿件内明确保留这些边界；实际作者信息、资助、利益冲突和公开数据代码安排需补齐。本轮实证补强与文字修改不能保证期刊直接录用。
'''
(O/'README_修订交付说明.md').write_text(readme)
# Final invariants: source membership, mixture purging and calibration sample counts.
xf=pd.read_parquet(R/'data/processed/primary_features.parquet').set_index('record_id');eligible=set(xf.groupby('source_block').mix_id.nunique().loc[lambda s:s>=8].index)
for folder,expected in [('controlled',315),('no_uci',310)]:
 plans=list((D/folder).glob('*/plan.json'));assert len(plans)==expected
 for p in plans:
  j=json.loads(p.read_text());f=xf.loc[j['fit_ids']];a=xf.loc[j['groups']['A']];bb=xf.loc[j['groups']['B']];t=xf.loc[j['groups']['T']]
  assert len(a)==len(bb);assert set(a.source_block)<=eligible and set(bb.source_block)<=eligible
  assert set(a.source_block)<=set(f.source_block);assert set(f.source_block).isdisjoint(set(bb.source_block)|set(t.source_block));assert set(f.mix_id).isdisjoint(set(a.mix_id)|set(bb.mix_id)|set(t.mix_id))
  if folder=='no_uci':assert all('dataset:D1' not in set(z.source_block) for z in [f,a,bb,t])
qa={'gpu_fits':gpu,'ridge_fits':ridge,'partition_invariants':'passed','documents':[]}
images=set()
for stem in ['CBM_R2_manuscript','CBM_R2_supplement']:
 md=(O/(stem+'.md')).read_text();assert '[[' not in md
 ims=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',md);assert len(ims)==7;assert all(Path(v).exists() for v in ims);images.update(map(Path,ims))
 body,bib=md.split('## References',1);refnums=set(map(int,re.findall(r'^\[(\d+)\]',bib,re.M)));cited=set()
 body=body.replace('[28, 62]','').replace('[2, 5]','').replace('[0.05, 20]','')
 for g in re.findall(r'\[(\d+(?:, \d+)*)\]',body):cited.update(map(int,g.split(', ')))
 assert cited==refnums,(stem,cited,refnums)
 pdf=pymupdf.open(O/(stem+'.pdf'));assert not any('\ufffd' in p.get_text() for p in pdf)
 with zipfile.ZipFile(O/(stem+'.docx')) as z:assert len([p for p in z.namelist() if p.startswith('word/media/')])>=7
 qa['documents'].append(dict(file=stem,pages=len(pdf),figures=len(ims),references=len(refnums)))
(O/'delivery_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2))
archive=O/'CBM_R2_revision_and_evidence.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 docsfiles=list(O.glob('CBM_R2_manuscript.*'))+list(O.glob('CBM_R2_supplement.*'))+[O/f for f in ['reviewer_R2_response_zh.md','CBM_R2_cover_letter_draft.md','README_修订交付说明.md','revision_manifest.json','delivery_qa.json','figure_source_key.csv','controlled_source_key.csv']]
 for p in docsfiles:
  if p.suffix=='.md':
   txt=p.read_text()
   for im in images:txt=txt.replace(']('+str(im)+')',']('+im.name+')')
   z.writestr(p.name,txt)
  else:z.write(p,p.name)
 for p in sorted(images):z.write(p,p.name)
 for p in D.rglob('*'):
  if p.is_file():z.write(p,'evidence/revision_r2/'+str(p.relative_to(D)))
 for p in (R/'results/revision_r1').glob('*'):
  if p.is_file() and p.suffix in ['.csv','.json']:z.write(p,'evidence/revision_r1/'+p.name)
 for glob in ['p3_coverage*.csv','p3_predictive*.csv','e1_review*trees.csv','p2_source_sizes.csv']:
  for p in (R/'results').glob(glob):z.write(p,'evidence/original_tables/'+p.name)
 for p in (R/'tools').glob('*revision_r2*.py'):z.write(p,'code/'+p.name)
 for p in (R/'figures/revision_r2').glob('*.pdf'):z.write(p,'figures_vector/'+p.name)
 for sub,name in [('illustrated','Figure_S1_synthetic'),('illustrated','Figure_2_prediction'),('revision_r1_supp','Figure_4_heterogeneity'),('revision_r1_supp','Figure_6_source_coverage'),('revision_r1_supp','Figure_7_tradeoff'),('revision_r1','R1_Fig4')]:z.write(R/'figures'/sub/(name+'.pdf'),'figures_vector/'+name+'.pdf')
 for p in [R/'paper/manuscript_reviewer_r2_template.md',R/'paper/reviewer_R2_response_template_zh.md']:z.write(p,'code/'+p.name)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(O/'package_sha256.txt').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
print(json.dumps(qa,ensure_ascii=False,indent=2));print('ZIP MB',round(archive.stat().st_size/1e6,2))
