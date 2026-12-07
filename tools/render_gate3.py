"""Generate Gate 3 report, figure and LaTeX numbers solely from completed results."""
from datetime import datetime,timezone
import json,os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parents[1]
OUT=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs')
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000']
LABELS={'split_cp_random':'Random-row CP (XGB)',
        'pooled_cp_source_cal':'Pooled source-held CP',
        'pooled_cp_normalized':'Normalised pooled CP',
        'cqr_source_cal':'Source-held CQR',
        'mondrian_source_cal':'Feature Mondrian',
        'weighted_cp_approx':'Estimated-weight CP',
        'gp_quantile':'GP posterior',
        'hcp_k0':'Source-rank CP',
        'xgb_hcp_k0':'Source-rank CP (XGB)',
        'xgb_pooled_source_cal':'Pooled source-held CP (XGB)'}


def pair(values,digits=3):
    v=np.asarray(values,float)
    if np.isinf(v).any():return 'infinite'
    return f'{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}'


def main():
    s=json.loads((R/'results/p3_summary.json').read_text());assert s['status']=='completed'
    point=pd.read_csv(R/'results/p3_predictive_by_seed.csv')
    cover=pd.read_csv(R/'results/p3_coverage_by_seed.csv')
    source=pd.read_csv(R/'results/p3_coverage_by_source.csv')
    inference=pd.read_csv(R/'results/p3_coverage_inference.csv')
    manifest=json.loads((R/'results/p3_manifest.json').read_text())
    models=manifest['config']['models']
    plt.rcParams.update({'font.size':8,'axes.linewidth':.8,'lines.linewidth':.8,
                         'xtick.major.width':.8,'ytick.major.width':.8,
                         'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600})
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.5),layout='constrained')
    x=np.arange(len(models))
    for i,scheme in enumerate(['random_rows','mix_grouped','loso']):
        means=[];sd=[]
        for model in models:
            v=point.loc[point.scheme.eq(scheme)&point.model.eq(model),'source_balanced_rmse']
            assert len(v)==5
            means.append(v.mean());sd.append(v.std(ddof=1))
        axes[0].errorbar(x+(i-1)*.23,means,yerr=sd,fmt='o',markersize=3,capsize=2,
                         color=COLORS[i],label=scheme.replace('_',' '))
    axes[0].set_xticks(x,models,rotation=25,ha='right')
    axes[0].set_ylabel('Source-balanced RMSE (MPa)');axes[0].legend(frameon=False)
    axes[0].set_title('(a) Prediction under three split protocols',loc='left')
    ordered=['split_cp_random','xgb_pooled_source_cal','xgb_hcp_k0','pooled_cp_source_cal',
             'cqr_source_cal','mondrian_source_cal','weighted_cp_approx','gp_quantile','hcp_k0']
    t=source[source.scheme.eq('loso')].groupby(['source','method']).coverage.mean().unstack()
    rng=np.random.default_rng(20261104)
    for i,method in enumerate(ordered):
        v=t[method].to_numpy();axes[1].scatter(i+rng.uniform(-.14,.14,len(v)),v,s=7,alpha=.45,color=COLORS[i%len(COLORS)])
        axes[1].scatter(i,v.mean(),s=27,marker='D',color='black',zorder=3)
    axes[1].axhline(.95,color='#D55E00',linestyle='--',linewidth=.8)
    axes[1].set_xticks(range(len(ordered)),[LABELS[m] for m in ordered],rotation=55,ha='right')
    axes[1].set_ylim(-.02,1.04);axes[1].set_ylabel('One-sided coverage')
    axes[1].set_title('(b) Coverage across 63 held sources',loc='left')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(False)
    fig.savefig(R/'figures/Fig3_prediction_coverage.pdf',bbox_inches='tight')
    fig.savefig(R/'figures/Fig3_prediction_coverage.png',dpi=600,bbox_inches='tight');plt.close(fig)
    # Table 3 preserves each predictor, rather than selecting the best outer score.
    lines=['% Generated from p3_predictive_by_seed.csv; five seeds, sample SD.',
           '\\begin{tabular}{lrrr}','\\hline',
           'Predictor & Random rows & Mix grouped & Source holdout \\\\', '\\hline']
    for model in models:
        vals=[pair(point.loc[point.scheme.eq(scheme)&point.model.eq(model),'source_balanced_rmse']).replace('±',r'$\pm$')
              for scheme in ['random_rows','mix_grouped','loso']]
        lines.append(model.replace('_',r'\_')+' & '+' & '.join(vals)+r' \\')
    lines+=['\\hline','\\end{tabular}','']
    (R/'paper/table_3_prediction.tex').write_text('\n'.join(lines))
    (R/'paper/fig3_caption.md').write_text(
        'Figure 3. (a) Source-balanced RMSE under random-row, mix-grouped and source-held protocols. '
        'Bars show the sample standard deviation over five fixed seeds; diagnostic test populations differ. '
        '(b) Each coloured point is one source coverage averaged over five seeds; black diamonds are '
        'source-balanced means. The dashed line is nominal 0.95. Infinite bounds count as covered '
        'and their frequency is reported separately. Source-rank coverage is marginal over the declared '
        'source/observation sampling scheme, not a guarantee for each arbitrary source.\n')
    h=s['H1'];report=['# Gate 3：GPU 预测基准与覆盖率诊断','',
        f'生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}','',
        '**所有固定 P3 任务已完成后才汇总本报告。** 数值来自结果 CSV，合成验收未混入。',
        f'输入实现：`{s.get("input_policy","original_v1")}`；预处理审计后重做的 GP/集成模型任务：{s.get("supported_input_refits",0)}。原实现异常结果留档，不作为神经网络优劣的证据。',
        f'原始网格完成 {manifest["model_jobs"]} 个模型任务，普通随机校准补充对照完成 315 个任务；每个任务 20 次搜索、3 个来源折、共 5 个种子。',
        f'超参数试验失败数：{s.get("failed_search_trials",0)}；逐项原因保存在 `results/p3_trial_failures.csv`，未改用 CPU 或删除留出来源。',
        f'GP 最终拟合数值恢复：{s.get("final_fit_float64_recoveries",0)} 次；保留既定参数，使用 GPU 双精度；原失败与恢复记录见 `results/p3_numerical_recoveries.json`。',
        '额外普通随机校准对照的定义在读取外层结果前登记；完整来源校准的行分数汇总明确另名，避免概念混同。','',
        '## E1：预测精度','',
        '下表为来源平衡 RMSE（MPa），均值 ± 五种子样本标准差。随机行/配合比分组的诊断测试总体与 LOSO 不同。','',
        '| 预测器 | 随机行 | 配合比分组 | 来源留出 |','|---|---:|---:|---:|']
    for model in models+['inner_cv_selected']:
        vals=[pair(point.loc[point.scheme.eq(scheme)&point.model.eq(model),'source_balanced_rmse'])
              for scheme in ['random_rows','mix_grouped','loso']]
        report.append('| '+model+' | '+' | '.join(vals)+' |')
    report+=['','## E2：来源留出覆盖率','',
        '| 方法 | 来源平衡覆盖率（五种子均值 ± SD） | 无限下界比例 | 平均单侧裕度（MPa） |',
        '|---|---:|---:|---:|']
    for method,g in cover[cover.scheme.eq('loso')].groupby('method',sort=True):
        report.append(f'| {LABELS.get(method,method)} | {pair(g.source_balanced_coverage,4)} | {g.infinite_lower_fraction.mean():.4f} | {pair(g.source_balanced_margin)} |')
    report+=['','## H1 的实际判断','',
        f'普通随机行校准的来源平衡覆盖率为 **{h["coverage"]:.4f}**；来源聚类 bootstrap 95% 区间为 '
        f'[{h["bootstrap_95"][0]:.4f}, {h["bootstrap_95"][1]:.4f}]；独立来源数 {h["independent_sources"]}。',
        f'预设判断：`{h["assessment"]}`；单侧来源级 Wilcoxon p={h["wilcoxon_one_sided_p"]:.6g}。',
        '若区间上限未低于 0.95，报告为尚未建立低于名义值的证据，不改假设或删来源来制造支持。','',
        '## 验证与解释边界','',
        '- 所有外层预测、内层模型选择及参数均在评估标签读取前冻结并校验 SHA-256。',
        '- 五种子、来源内多个观测和重复试配不会增加独立来源数。',
        '- 来源秩方法针对来源/观测边际覆盖，不是任意新搅拌站的逐来源条件保证。',
        '- GP 使用含观测噪声的预测标准差；标准差、分位数宽度、经验校准裕度分别报告。',
        '- 学习密度比是近似比较方法，不声称精确有限样本保证。',
        '- 逐行无穷界、无解和失败试验保留；未按结果修改排放系数。',
        '- 没有把这一阶段的预测/覆盖结果称为已验证的减碳或实际生产强度保证。','',
        '## 下一阶段','',
        '按作者已授权的常规自主执行安排，继续准备 P4 固定共同来源的 k=0/1/3/5/10 曲线。',
        '共同预算的校准来源集合变化时重新调参/拟合，不复用含新校准标签的旧模型。','']
    (R/'reports/gate_3.md').write_text('\n'.join(report))
    # Keep data-generated macros and replace only the P3 block on repeat rendering.
    number_path=R/'paper/auto_numbers.tex';text=number_path.read_text().split('% P3 generated numbers')[0]
    text+='% P3 generated numbers\n'
    for key,value in [('PThreeRandomCoverage',h['coverage']),('PThreeRandomCoverageLo',h['bootstrap_95'][0]),
                      ('PThreeRandomCoverageHi',h['bootstrap_95'][1])]:
        text+=f'\\newcommand{{\\{key}}}{{{value:.4f}}}\n'
    number_path.write_text(text)
    OUT.mkdir(parents=True,exist_ok=True)
    for src,dest in [('reports/gate_3.md','Gate3_GPU预测与覆盖率报告.md'),
                     ('figures/Fig3_prediction_coverage.pdf','Fig3_prediction_coverage.pdf'),
                     ('figures/Fig3_prediction_coverage.png','Fig3_prediction_coverage.png'),
                     ('results/p3_predictive_by_seed.csv','P3_预测指标_五种子.csv'),
                     ('results/p3_coverage_by_seed.csv','P3_覆盖指标_五种子.csv')]:shutil.copyfile(R/src,OUT/dest)
    state=json.loads((R/'results/research_state.json').read_text())
    state.update(phase='P3',status='completed',current_step='Gate_3_report_generated_P4_ready',updated_at_utc=datetime.now(timezone.utc).isoformat())
    (R/'results/research_state.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    print(R/'reports/gate_3.md')


if __name__=='__main__':main()
