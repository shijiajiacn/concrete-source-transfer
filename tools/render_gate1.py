"""Render a reviewable Gate 1 report with measured counts exclusively from results JSON."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text())


def sheet(d, part, name=None):
    for f in d['file_inventories']:
        if part in f.get('path', ''):
            for s in f.get('sheets', []):
                if name is None or s['sheet'].strip() == name:
                    return s
    raise KeyError((part, name))


def main():
    ds = {x['dataset_id']:x for x in load('results/data_inventory.json')}
    ac = load('results/data_acquisition.json')
    ref = load('results/reference_summary.json')
    findings = load('configs/p1_findings.json')
    math = load('results/protocol_math_checks.json')
    smoke = load('results/gpu_smoke_test.json')
    ens = load('results/gpu_ensemble_check.json')['backends']['deep_ens']
    backend_path = ROOT/'results/gpu_backend_check.json'
    backends = json.loads(backend_path.read_text())['backends'] if backend_path.exists() else {}
    d2 = sheet(ds['D2'], 'SCM-based')
    box = ds['D3']['file_inventories'][0]
    table = [
        ('D1', str(ds['D1']['file_inventories'][0]['data_rows']), '数据集块，无逐条来源 ID'),
        ('D2', str(d2['row_count_by_nonempty_first_input']),
         f"解析出 {d2['source_count']} 个 R 编号；{d2['unparsed_mix_id_count']} 条 ID 待修复；{d2['sources_with_at_least_8_raw_rows']} 个已解析来源有至少八条原始记录，尚未去重/清洗"),
        ('D3', str(box['data_rows']), f"{len(box['source_counts'])} 个匿名来源标签；{box['unique_mix_name_source_pairs']} 个名称与来源组合；{box['zero_coarse_aggregate_rows']} 条零粗骨料记录，可能为砂浆"),
        ('D4', str(sheet(ds['D4'],'Compressive_Strength')['row_count_by_nonempty_first_input']), '抗压主表没有来源 ID；另附氯离子渗透表'),
        ('D5', str(sheet(ds['D5'],'.xlsx','抗压强度')['row_count_by_nonempty_first_input']), '工业抗压表，无逐盘料源标签；另有坍落度表'),
        ('D6', str(sheet(ds['D6'],'.xlsx','Literature')['row_count_by_nonempty_first_input']),
         f"文献表；另有 {sheet(ds['D6'],'.xlsx','Synthetic')['row_count_by_nonempty_first_input']} 条合成记录，不能用于真实验证")]
    now = datetime.now(timezone.utc).isoformat()
    lines = ['# Gate 1：数据与查新初核报告', '', f'生成时间（UTC）：{now}', '',
       '建议：按下列已记录修正条件审核后进入 P2。正式实验尚未开始。', '',
       '本轮完成公开数据获取、许可及文件校验、结构查验、候选文献元数据核验和关键邻近工作初核。',
       '关键文献的结论核查范围列在查新表中；摘要或部分章节核查不等同于全文系统综述。', '',
       '## 数据交付', '',
       f"D1–D6 中 {sum(d['status']=='downloaded' for d in ac)} 套已下载；清单记录 {sum(len(d['files']) for d in ac)} 个原始文件。",
       'Mendeley 文件已逐个与仓库 SHA-256 匹配；UCI 与固定 Git 修订的 BOxCrete 保存了本地 SHA-256。',
       '原始下载文件只读。下载附带的 notebook 没有执行。', '',
       '| 数据集 | 本轮计数 | 来源与准入问题 |', '|---|---:|---|']
    lines += [f'| {a} | {b} | {c} |' for a,b,c in table]
    lines += ['', '这里的计数是原始表结构计数，不是清洗后的有效训练样本数，不能直接相加当作独立配合比或来源数量。', '',
              '各数据集的许可与 DOI 见 `results/data_acquisition.json`。Mendeley 与 UCI 为 CC BY；BOxCrete 仓库为 MIT。', '',
              '## 建模前需要修正的数据假设', '']
    for d in findings['data_decisions']:
        lines += [f"- **{d['dataset']}**：{d['issue']} {d['proposal']} [原始来源]({d['evidence']})"]
    lines += ['',f"BOxCrete 按 psi 转 MPa 的系数为 {math['psi_to_MPa']}；任务书采用的 ksi 系数为 {math['taskbook_ksi_factor']}。这会造成约千倍比例错误，已在进入任何真实训练前发现。", '',
              '## 文献元数据与查新', '',
              f"候选文献共 {ref.get('total_verified',ref['crossref_verified'])} 篇通过元数据核验，其中 Crossref {ref['crossref_verified']} 篇，DataCite {ref.get('datacite_verified',0)} 篇。",
              f"按已记录的出版年定义，近三年文献 {ref['recent_count']} 篇，占 {ref['recent_fraction']:.1%}；{ref['unresolved_or_manual']} 条检索请求仍未解决，已排除在候选 CSV 外。",
              'CSV 为 `paper/refs_candidates.csv`，原始注册机构响应存入 `results/ref_metadata/`。', '',
              '| 邻近研究 | 已核查范围 | 对研究定位的影响 |', '|---|---|---|']
    for d in findings['novelty_review']:
        lines.append(f"| [{d['work']}](https://doi.org/{d['doi']}) | {d['review_level']} | {d['finding']} |")
    lines += ['', findings['novelty_conclusion'], '', '**建议主线**：'+findings['proposed_focus'], '',
              '待完成的全文审查：'+findings['pending_fulltext_review'], '',
              'JMLR 正式文章的题名、作者、年份通过官方页面确认；注册机构验证使用其 arXiv 预印本 DOI，并不将预印本年份冒充正式出版年份。', '',
              '## 在预注册前需要讲清的保证与统计单位', '',
              f"单独采用每个校准来源一个独立分数的秩分位数时，在名义覆盖 {math['nominal_coverage']:.0%} 下至少需要 {math['minimum_calibration_groups_for_finite_single_rank_quantile']} 个独立校准来源，才能得到有限的该形式下界。",
              '这是特定秩构造的有限样本计算，不是对所有层次保形算法的普遍不可能结论。来源重复抽样与随机种子不会增加独立来源数。', '',
              '- 所需来源间与来源内可交换性必须写进假设；不能把来源边际覆盖改写成任意具体搅拌站的条件保证。',
              '- 当前任务书中混合不同 LOSO 拟合模型的分数，不自动继承标准 split conformal 定理，需要明确分组训练/校准或另行论证。',
              '- 同一来源中重复抽试配应纳入完整流程；配合比重复龄期不得作为不同试配盘。',
              '- Jin–Candès 控制被选集合的 FDR；再从该集合中按最低 GWP 选一个，不能直接沿用原保证。',
              '- 允许无解/弃权时，联合误选概率与“在已输出设计中”的条件失效率不同，两者及无解率均需报告。',
              f"- 即使观察到零失败，按独立决策计算的双侧 Wilson 区间要达到上界不超过名义失效率，仍需至少 {math['zero_failures_minimum_independent_decisions_for_two_sided_95_wilson_upper_at_most_alpha']} 个独立决策。相同来源上的重复抽样不能直接充当这些独立决策。",
              '- 以来源为单位的统计与 bootstrap 为主；不得把重复种子和重复候选选择伪装成新增独立证据。', '',
              '以上数值由 `tools/protocol_math_checks.py` 生成到 `results/protocol_math_checks.json`；不是 H1–H4 的实验结果。', '',
              '## GPU 与执行环境', '',
              f"硬件基础验收：{smoke['gpu_name']}，CUDA 可用性为 {smoke['cuda_available']}，矩阵运算与反向传播均通过。",
              f"深度集成合成测试：{len(ens['seeds'])} 个种子均完成 CUDA 训练与损失下降检查。",
              '这些只证明训练后端可运行，不构成混凝土预测性能或方法优越性的证据。', '']
    if backends:
        lines += ['| 训练后端 | 当前验收状态 |', '|---|---|']
        lines += [f"| {k} | {v['status']} |" for k,v in backends.items()]
    else:
        lines += ['其他模型依赖与 GPU 后端验收仍在进行，当前状态以 `reports/progress.md` 和 `logs/install_models.log` 为准。']
    lines += ['', '工作区保持使用 `.venv/bin/python` / `.venv/bin/pip`；使用现有 Python，记录与原任务书 conda 环境方案的偏离。',
              '首次全量安装出现 wheel 哈希校验失败而停止，错误输出未标明具体包，没有绕过校验。现用面向既有 CUDA 运行环境的 XGBoost 固定版本恢复安装，最终兼容性由 GPU 后端实测确认。',
              '迁移后原始文件哈希复核一致，CUDA 复核通过。依赖安装曾中断，现以工作区显式 tmux socket 恢复；系统关闭仍会终止进程。', '',
              '## 尚未解决与下一阶段', '', findings['jgj55_status'], '', findings['tabpfn_status'], '',
              'P2 将执行：来源修复、单位/试件审计、配合比去重、特征准入、分组定义、排放因子证据与预注册。当前未读取模型留出表现、未选择超参数、未计算任何 H1–H4 指标。', '',
              '所有数据集调整基于标签表现不可见时的结构与可比性证据；不按有利/不利预测效果删除来源。', '',
              '## 作者审核项', '',
              '- 审核单位修正、D4 整表来源块及 D6 合成记录隔离、缺失元数据保留策略。',
              '- 审核把研究定位收窄到来源边际可靠性、试配预算与选择后验证，并在预注册前明确保证的抽样假设。',
              '- 确认后进入 P2；规范原件与排放因子在正式规范设计比较前另行核实。', '',
              '任务书第 8 节要求阶段结束后“停下来等作者确认”。本报告是 Gate 1 审核材料；不会据此声称已取得正向结果或论文可录用。', '']
    text='\n'.join(lines)
    (ROOT/'reports/gate_1.md').write_text(text)
    summary={'generated_at_utc':now,'status':'gate_1_ready_for_author_review',
             'datasets_downloaded':sum(d['status']=='downloaded' for d in ac),
             'raw_files':sum(len(d['files']) for d in ac),
             'verified_candidate_references':ref.get('total_verified',ref['crossref_verified']),
             'gpu_backend_status':{k:v['status'] for k,v in backends.items()},
             'formal_research_experiments_started':False}
    (ROOT/'results/gate_1_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(ROOT/'reports/gate_1.md')


if __name__ == '__main__': main()
