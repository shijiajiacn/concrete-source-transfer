"""Render visible progress from actual artifacts and live job state; no invented percentages."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import time
import argparse

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs')


def read_json(name, default=None):
    try: return json.loads((ROOT / name).read_text())
    except (FileNotFoundError, json.JSONDecodeError): return default


def render():
    datasets = read_json('results/data_acquisition.json', [])
    refs = read_json('results/reference_summary.json', {})
    gpu = read_json('results/gpu_smoke_test.json', {})
    ensemble = read_json('results/gpu_ensemble_check.json', {}).get('backends', {}).get('deep_ens', {})
    backends = read_json('results/gpu_backend_check.json', {}).get('backends', {})
    research = read_json('results/research_state.json', {})
    audit = read_json('results/p2_audit_summary.json', {})
    job = read_json('results/environment_job_state.json', {})
    live = False
    pid = job.get('pid')
    if pid:
        try:
            cmdline = Path(f'/proc/{pid}/cmdline').read_text().replace('\0', ' ')
            live = 'complete_environment.sh' in cmdline
        except (FileNotFoundError, ProcessLookupError, PermissionError): pass
    env_complete = (ROOT / 'results/environment_job_completed.txt').exists()
    env_state = '检查结束（后端状态见下方）' if env_complete else '运行中' if live else '进程未运行，待恢复'
    downloaded = sum(x.get('status') == 'downloaded' for x in datasets)
    gate = ROOT / 'reports/gate_1.md'
    stages = [
        ('3090 基础运算', '已通过' if gpu.get('status') == 'passed' else '待检查', '矩阵运算、反向传播、合成训练'),
        ('GPU 深度集成', ensemble.get('status', '未开始'), f"已完成 {len(ensemble.get('seeds', []))} 个合成数据随机种子"),
        ('D1–D6 原始数据', f'{downloaded}/{len(datasets)} 套已下载', '原始文件、许可元数据和 SHA-256 已保存'),
        ('参考文献元数据', f"{refs.get('total_verified', refs.get('crossref_verified', 0))} 篇核验通过", f"Crossref {refs.get('crossref_verified',0)} / DataCite {refs.get('datacite_verified',0)}；{refs.get('unresolved_or_manual', 0)} 项待核实；尚非全文审查"),
        ('模型依赖与 GPU 后端', env_state, 'XGBoost / CatBoost / GPyTorch / LightGBM 后端验收'),
        ('Gate 1 报告', '作者已通过' if research.get('gate_1_author_approved') else '已生成，待作者审核' if gate.exists() else '整理中', '数据与查新发现、方法假设和偏离项'),
        ('P2 数据清洗', f"主分析暂保留 {audit['primary_rows_after_duplicate_mean']} 行" if audit else '运行中' if research.get('phase')=='P2' else '未开始', '结构准入、单位、来源、重复与泄漏审计'),
        ('P2 图表与预注册', '已完成，Gate 2 待审核' if (ROOT/'reports/gate_2.md').exists() else '运行中' if research.get('phase')=='P2' else '未开始', 'Fig. 2 / Tab. 1–2 / 排放因子候选 / 已提交 prereg.md'),
        ('P3–P6 正式实验', '未开始', '目前没有真实混凝土性能实验结果'),
        ('P7 英文论文', '未开始', '实验完成后从真实结果生成数值')]
    d = {'updated_at_utc': datetime.now(timezone.utc).isoformat(),
         'stages': [dict(step=a, status=b, evidence=c) for a,b,c in stages],
         'environment_job_live': live, 'gpu_backends': backends}
    (ROOT / 'results/progress.json').write_text(json.dumps(d, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 混凝土可靠反向设计：当前进度', '',
             f"更新于 UTC：{d['updated_at_utc']}", '',
             f"当前阶段：{research.get('phase','P1')}；状态：{research.get('status','running')}。正式混凝土性能实验尚未开始。", '',
             '| 工作 | 状态 | 证据 / 下一步 |', '|---|---|---|']
    lines += [f'| {a} | {b} | {c} |' for a,b,c in stages]
    if backends:
        lines += ['', '## GPU 后端实测', '', '| 后端 | 状态 |', '|---|---|']
        lines += [f"| {k} | {v['status']} |" for k,v in backends.items()]
    lines += ['', '## 当前安装日志末尾', '', '```text']
    p = ROOT / 'logs/install_models.log'
    lines += p.read_text(errors='replace').splitlines()[-6:] if p.exists() else ['暂无日志']
    lines += ['```']
    if live and p.exists():
        matches = re.findall(r'Downloading ([^\s]+\.whl) \(([\d.]+) MB\)',p.read_text(errors='replace'))
        if matches:
            filename, total_mb = matches[-1]
            partials = list(Path('/tmp').glob('pip-unpack-*/'+filename))
            if partials:
                completed_mb = max(f.stat().st_size for f in partials)/1e6
                lines += ['',f'当前包实测下载量：`{filename}` {completed_mb:.1f} / {total_mb} MB。',
                          '这是当前文件的下载量，不代表整个项目的完成比例。']
    lines += ['', '## 已发现的关键问题', '',
              '- BOxCrete 强度列为 psi，任务书中的 ksi 换算需要修正。',
              '- D4 抗压表没有文献/报告 ID，需要调整来源定义。',
              '- D6 的文献实测和合成记录必须分开；合成记录不作实测验证。',
              '- 已有保形约束反向优化及少样本工厂校准工作，论文创新需进一步收窄。', '',
              '本页按实际文件与进程状态生成；任务被中断时会显示进程未运行。',
              '后台作业存活期间定期更新。WSL 关闭或重启后，更新器也需要恢复。', '']
    text = '\n'.join(lines)
    (ROOT / 'reports/progress.md').write_text(text)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / '研究进度.md').write_text(text)
    print(ROOT / 'reports/progress.md', flush=True)
    return d


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        state = render()
        if not args.watch: break
        research=read_json('results/research_state.json',{})
        if research.get('status')=='waiting_for_author': break
        if research.get('phase')!='P2' and (ROOT / 'results/environment_job_completed.txt').exists(): break
        time.sleep(20)
