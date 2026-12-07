"""Generate the P2 audit and Gate 2 review from recorded, reproducible outputs."""
from datetime import datetime,timezone
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def load(name):return json.loads((ROOT/name).read_text())


def main():
    a=load('results/p2_audit_summary.json');v=load('results/p2_validation.json')
    assumptions=load('results/p2_assumptions.json');reg=load('results/prereg_registration.json')
    appendix=load('results/prereg_appendices.json')
    repairs=load('results/p2_source_repairs.json');datasets=pd.read_csv(ROOT/'results/p2_dataset_summary.csv')
    replicates=load('results/p2_replicate_audit.json')
    feasibility=load('results/p2_feasibility_limits.json')
    gpu=load('results/gpu_backend_check.json')['backends']
    raw=pd.read_parquet(ROOT/'data/processed/all_records_audited.parquet')
    observed=raw[~raw.synthetic]
    audit=['# 数据统一与审计报告', '',
        '本报告只涉及数据整理、固定质量控制和输入特征；没有预测性能或设计结果。', '',
        f"原始观察记录 {a['raw_rows_observed']} 条；另存合成记录 {a['synthetic_rows_excluded']} 条，不作为真实验证。",
        f"主分析准入后为 {a['primary_eligible_before_merge']} 条，完全重复记录合并减少 {a['duplicates_collapsed']} 条，最终 {a['primary_rows_after_duplicate_mean']} 条。",
        f"共有 {v['unique_primary_mixes']} 个配合比分组、{a['primary_source_blocks']} 个来源块；{a['evaluation_source_blocks']} 个来源可留出评估，{a['train_only_source_blocks']} 个来源只用于训练。", '',
        '| 数据集 | 原始实测记录 | 主分析准入（合并前） | 合并后主分析记录 |', '|---|---:|---:|---:|']
    for r in datasets.to_dict('records'):
        audit.append(f"| {r['dataset']} | {r['observed_rows']} | {r['eligible_before_duplicate_mean']} | {r['primary_rows_after_mean']} |")
    audit += ['', '## 固定规则与排除的含义', '',
        '- 仅对完整原材料质量向量计算总质量并按任务书范围检查；缺失 SP 等不被当作零。',
        '- w/b、非正/缺失强度、负原材料量分别记录；标记可重叠，不能直接相加作为剔除总数。',
        '- D3 零粗骨料记录不进入普通混凝土主分析；D5 也有零粗骨料记录，但整个 D5 已因单位待核实保留在辅助表。',
        '- D4 缺少 SP 和 SF，D5 计量单位未独立确认，D6 缺龄期与完整配料，暂不进入共同特征主分析；原始及整理记录全部保留。',
        '- D6 Synthetic 单独保存。文献实测表缺失强度的记录保留缺失标记，不作真实成败判定。', '',
        '## 来源修复、重复与泄漏', '',
        f"D2 中 {len(repairs)} 条缺少 R 编号前缀的记录，使用原工作簿显式合并的 Reference 单元格恢复来源；未凭相邻编号虚构来源。",
        f"跨数据集特征容差检测记录 {a['tolerance_linked_cross_dataset_row_pairs']} 个行对；连接来源块并共享 mix 分组，但相近配合比不合并强度。",
        '完全重复标签均值仅在同一来源块、精确配料、龄期、温度及已发表强度尺度一致时计算；保留 origin_record_ids 与 duplicate_n。',
        f"输入相同的 {replicates['input_identical_groups_averaged']} 个合并组中，{replicates['groups_with_different_strength_values']} 个组的原始强度值不完全相同。E7 将保留不平均标签的敏感性分析；输入相同不等于已核实同一物理批次。",
        '本轮复核纠正了早期将容差链接用于均值键的实现；此前预览计数被审计后的精确重复计数取代。没有模型结果参与该修正。', '',
        '## 逐来源可追溯文件', '',
        '- `results/p2_source_audit.csv`：逐数据集与来源的质量及准入标记计数。',
        '- `results/p2_source_repairs.json`：来源修复证据。',
        '- `results/p2_cross_dataset_links.json`：跨数据集相近配料链接。',
        '- `results/p2_source_sizes.csv`：唯一配合比、可试配预算和评估准入。',
        '- `all_records_audited.parquet`：包括未准入和合成记录的完整逐行整理表。',
        '- `primary_features.parquet` / `primary_labels.parquet`：默认建模特征与标签分离。', '',
        '## 单位与试件', '',
        'D3 的 psi 按已记录系数换成 MPa；D2 采用仓库存放的圆柱等效强度，不作第二次换算。未知试件形状不伪造。',
        '本数据尚不足以把全部观测直接当成中国立方体等级验证。原始 MPa 阈值分析与后续规范等级情景必须分开。',
        'paste_vol 使用明示的名义密度；仅为派生描述符，不作为实测体积，也不据此删数据或声称规范合规。', '',
        '## 输入图表与标签隔离', '',
        'Fig. 2 为来源样本规模及 cement、w/b、SCM fraction 的输入分布；箱线图隐藏离群点标记，但统计没有因此删除样本。',
        '图表未使用强度分布选模型。数据处理器只为缺失和非正值质量检查接触标签，尚未读取任何留源模型评价结果。', '']
    (ROOT/'data/processed/audit_report.md').write_text('\n'.join(audit))
    lines=['# Gate 2：数据、预注册与排放因子审核', '',
        f"生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}", '',
        'Gate 1 已由作者通过。本轮已完成数据统一、来源与重复审计、输入图表、特征表、预注册和划分隔离验证。',
        '正式混凝土建模、保形覆盖及反向设计实验尚未开始。以下是数据与协议审核，不是正向改进结果。', '',
        '## 可直接审核的交付', '',
        f"- 主分析：{a['primary_rows_after_duplicate_mean']} 条、{v['unique_primary_mixes']} 个配合比分组、{a['primary_source_blocks']} 个来源块。",
        f"- 来源评估：{a['evaluation_source_blocks']} 个可留出来源；固定全预算共同比较可用 {a['candidate_pool_source_counts_by_k']['10']} 个来源。",
        '- `data/processed/audit_report.md` 与逐来源 CSV；原始记录全部可追溯。',
        '- `figures/Fig2_data_overview.pdf`（矢量）与 PNG；`paper/table_1_data.tex`、`paper/table_2_features.tex` 自动生成。',
        f"- 预注册原始提交：`{reg['git_commit']}`；原始正文 SHA-256：`{reg['sha256']}`。",
        f"- 只追加解释后的当前文档 SHA-256：`{appendix['current_document_sha256']}`；原始正文前缀保持不变且已程序验证。",
        f"- 划分隔离检查：{v['all_source_plans']} 组一般来源计划、{v['common_budget_plans']} 组共同预算计划通过；{v['label_guard_denials']} 次越权/过早标签访问均被拒绝。", '',
        '## 数据准入的具体范围', '']
    lines += ['| 数据集 | 原始实测记录 | 主分析准入（合并前） | 合并后主分析记录 |', '|---|---:|---:|---:|']
    for r in datasets.to_dict('records'):
        lines.append(f"| {r['dataset']} | {r['observed_rows']} | {r['eligible_before_duplicate_mean']} | {r['primary_rows_after_mean']} |")
    lines += ['', 'D4/D5/D6 不因预测效果差而删除；它们因可比性或元数据未齐保留为辅助外部队列。任何后续准入需证据与预注册追加说明。', '',
        '## 排放因子候选值：本轮需要作者确认', '',
        '统一单位 kgCO2e/kg。该基准混合了中国标准、英国行业资料和文献系数，属于比较筛选的参考清单，不是特定地区或搅拌站 EPD。', '',
        '| 材料 | 候选系数 | 来源与口径 |', '|---|---:|---|']
    for name,d in assumptions['factors']['base'].items():
        value='未指定；非零时禁止完整 GWP 核算' if d['value'] is None else f"{d['value']:.8g}"
        source=d.get('source',d.get('reason',''))
        if d.get('url'):source=f"[{source}]({d['url']})"
        lines.append(f'| {name} | {value} | {source} |')
    lines += ['', '标准原始 PDF 已读取附录对应页并保存证据；吨到千克的换算已程序检查。行业 Fact Sheet 的经济分配口径与不含运输范围已标注。',
        'SF 与 SP 是文献筛选系数，底层 EPD 和产品固含量并未逐个核实；作者可要求改用有明确产品边界的 EPD。',
        '将做单因子正负扰动及不同分配/地区情景；不能只把全部因子同比缩放来代替稳健性分析。',
        'D3 原始 GWP 的单位与边界仍未独立确认，因此未声称候选清单已经通过它校验，也没有拟合缩放让二者人为吻合。', '',
        '## 名义密度候选值', '',
        '统一单位 kg/m³，以下是建模假设，并非这些来源实际测量的密度。paste_vol 仅作为名义描述符，不据此删数据或认定工程体积合格。', '',
        '| 原料 | 候选密度 |', '|---|---:|',
        *[f"| {name} | {value if value is not None else '未指定'} |" for name,value in assumptions['densities']['values'].items()], '',
        '## 在实验前固化的解释边界', '',
        '- 目标首先是来源边际覆盖与真实候选筛选。不会承诺每个任意新搅拌站的条件保证。',
        '- 来源主要指文献与数据库块，缺少逐盘真实料源描述；试配预算是对归档观测的回溯模拟。',
        '- 试配数按唯一配合比计算；重复龄期、种子和试配抽样不增加独立来源数。',
        '- FDR、联合失效与已输出方案中的条件失效率分别报告，不把它们相互替换。',
        '- 立方体等级与存档圆柱等效强度不可混称；规范启发的裕度比较和规范原文验证分别标记。',
        '- 存档强度常为已发表试件或批次汇总；回溯失败是该存档标签低于阈值，不能称为生产批次特征强度认证。',
        '- 低来源数、无限下界、无解率及不支持的假设都保留，不按是否有利于论文进行筛选。', '',
        f"前瞻统计能力计算：即使在共同预算的 {feasibility['common_budget_sources']} 个独立来源各作一次决策且观察到零失败，双侧 Wilson 区间上界仍约为 {feasibility['zero_failures_two_sided_95_wilson_upper']:.1%}。因此不能用反复抽样制造新增独立来源，再把零失败包装成已获经验认证的条件风险保证。该数字是数学可行性计算，不是实验结果。", '',
        '## GPU 后端验收', '', '| 后端 | 实测状态 |', '|---|---|',
        *[f"| {name} | {record['status']} |" for name,record in gpu.items()], '',
        'LightGBM 已按 CUDA 编译参数源码构建；其分位数目标已另行实测。XGBoost 和 CatBoost 设备数组训练/预测已实测。以上均为合成数据环境测试。', '',
        '## 本轮偏离与未完成项', '',
        '- 现有 `.venv` 的 Python 环境沿用工作区要求，没有创建任务书示例中的 conda 环境。',
        '- 试件逐条换算缺乏充分原始元数据，未把 EN 等级对照硬当作单个试件的转换公式。',
        '- JGJ 55 原始全文仍待取得；正式规范基线和可行域参数不会凭记忆填写。',
        '- 排放清单与名义密度等待作者确认；当前未计算混合料 GWP 或进行低碳优化。',
        '- TabPFN 权重许可尚未核实与接受；未下载其权重。',
        '- 最接近研究的全文逐节比较仍需补充，现阶段查新结论仍限于已记录阅读范围。', '',
        '## Gate 2 审核项', '',
        '请审核：主数据准入与缺失元数据策略、预注册与原始强度尺度解释，以及排放因子/密度候选值。',
        '确认后进入 P3：严格嵌套来源划分下的 GPU 预测基准与覆盖率诊断。',
        '任务书第 8 节要求阶段结束后“停下来等作者确认”；排放因子还在第 4.3 节明确要求作者最终确认。', '']
    (ROOT/'reports/gate_2.md').write_text('\n'.join(lines))
    caption=f"Figure 2. Audited input data overview ({a['primary_rows_after_duplicate_mean']} records, {v['unique_primary_mixes']} mix groups, {a['primary_source_blocks']} source blocks). (a) Distinct mixes per source block, sorted, on a logarithmic scale, including training-only small sources. (b–d) Cement, water/binder ratio and SCM/binder fraction by primary dataset. Boxes show interquartile ranges and medians; whiskers follow the standard 1.5-IQR rule. Outlier symbols are hidden for clarity; no observations are removed for this plot. No held-source strength outcomes are used."
    (ROOT/'paper/fig2_caption.md').write_text(caption+'\n')
    (ROOT/'results/gate_2_summary.json').write_text(json.dumps({'status':'ready_for_author_review',
        'primary_records':a['primary_rows_after_duplicate_mean'],'source_blocks':a['primary_source_blocks'],
        'evaluation_source_blocks':a['evaluation_source_blocks'],'common_trial_budget_sources':a['candidate_pool_source_counts_by_k']['10'],
        'preregistered':True,'formal_model_fits':0,'emission_factors_author_approved':False},indent=2)+'\n')
    print(ROOT/'reports/gate_2.md')


if __name__=='__main__':main()
