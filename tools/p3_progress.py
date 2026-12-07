"""Live progress from persisted trials, process liveness and nvidia-smi."""
from datetime import datetime,timezone
import argparse,csv,json,os
from pathlib import Path
import subprocess,time

R=Path(__file__).resolve().parents[1]
PUBLIC=Path('/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs')


def read(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}


def live(pid):
    try:
        cmd=Path(f'/proc/{pid}/cmdline').read_text()
        return any(n in cmd for n in ['run_p3.py','run_p3_random_calibration.py','run_p3_supported.py'])
    except (FileNotFoundError,PermissionError,TypeError):return False


def worker_live(pid):
    try:
        cmd=Path(f'/proc/{pid}/cmdline').read_text()
        return 'spawn_main' in cmd or 'run_p3.py' in cmd
    except (FileNotFoundError,PermissionError,TypeError):return False


def render():
    now=datetime.now(timezone.utc).isoformat()
    research=read(R/'results/research_state.json');manifest=read(R/'results/p3_manifest.json')
    job=read(R/'results/p3_job_state.json')
    states=[read(p) for p in (R/'results/p3').glob('*/*/state.json')]
    states.extend(read(p) for p in (R/'results/p3_randomcal').glob('*/state.json'))
    for p in (R/'results/p3_supported').glob('*/*/state.json'):
        item=read(p);item['implementation_version']='输入修正版';states.append(item)
    complete=[s for s in states if s.get('status')=='completed']
    failed=[s for s in states if s.get('status')=='failed']
    running=[s for s in states if s.get('status')=='running' and worker_live(s.get('pid'))]
    trials=sum(s.get('completed_trials',0) for s in states)
    random_job=read(R/'results/p3_randomcal_job_state.json')
    supported_job=read(R/'results/p3_supported_job_state.json')
    driver_live=live(job.get('pid')) or live(random_job.get('pid')) or live(supported_job.get('pid'))
    correcting=(R/'results/p3_input_support_audit.json').exists()
    total=manifest.get('model_jobs',1950)+315+(650 if correcting else 0)
    hardware='GPU 查询未返回'
    try:
        sample=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        if sample.returncode==0:
            fields=next(csv.reader([sample.stdout.strip()]));name,util,used,mem,temp,power=[x.strip() for x in fields]
            hardware=f'{name}；利用率 {util}%；显存 {used}/{mem} MiB；温度 {temp} °C；功率 {power} W'
            logfile=R/'logs/p3_gpu_telemetry.csv';new=not logfile.exists()
            with logfile.open('a') as f:
                writer=csv.writer(f)
                if new:writer.writerow(['utc','name','gpu_util_pct','memory_used_MiB','memory_total_MiB','temp_C','power_W'])
                writer.writerow([now]+[x.strip() for x in fields])
    except Exception as exc:hardware=str(exc)
    status='运行中' if driver_live else '训练已完成' if job.get('status')=='completed' else '训练进程未运行；需检查日志并恢复'
    stage_status=research.get('status','implementing')
    if not job:status='正式 GPU 实验代码与协议检查中，训练尚未启动'
    lines=['# 混凝土研究：实时进度','',f'更新于 UTC：{now}','',
           f'当前阶段：**{research.get("phase","P3")}**；{status}。',
           'Gate 1、Gate 2 均已通过；常规实现选择由代理自主处理。','',
           f'**GPU 实测：{hardware}**','',
           '| 项目 | 实际完成 | 总计划 |','|---|---:|---:|',
           '| 数据审计主分析记录 | 2735 | 2735 |',
           '| 真实来源块 | 136 | 136 |',
           '| GPU 后端验收 | 5 | 5 |',
           f'| 完整模型任务（调参 + 最终拟合） | {len(complete)} | {total} |',
           f'| 已尝试的超参数试验（每次 3 折） | {trials} | {total*manifest.get("config",{}).get("optuna_trials",20)} |',
           f'| 失败模型任务（保留待修复） | {len(failed)} | 0 为目标 |','',
           '任务完成比例只对应 P3 模型任务，不代表整篇论文的完成比例。',
           '实际 GPU 利用率随训练、参数准备和文件保存变化；不会为提高占用率加入无效计算。','',
           '## 当前训练','',
           '| 模型 | 外层划分 | 来源 | 种子 | 搜索进度 | 当前步骤 |',
           '|---|---|---|---:|---|---|']
    for s in running:
        label=s['model']+('（输入修正版）' if s.get('implementation_version') else '')
        lines.append(f'| {label} | {s["scheme"]} | {s["source"]} | {s["seed"]} | {s.get("completed_trials",0)}/{s["total_trials"]} | {s.get("current_step")}；折 {s.get("fold","—")} |')
    if not running:lines+=['| — | — | — | — | — | 等待调度或检查中 |']
    if complete:
        lines+=['','## 已完成任务（按模型）','','| 模型 | 已完成任务 | 单任务实测中位耗时（秒） |','|---|---:|---:|']
        import statistics
        for name in manifest.get('config',{}).get('models',[])+['xgb_randomcal']:
            items=[s for s in complete if s['model']==name]
            if items:lines.append(f'| {name} | {len(items)} | {statistics.median(s.get("elapsed_this_invocation_seconds",0) for s in items):.1f} |')
    if failed:
        lines+=['','## 待修复的失败任务','']+[f'- {s["model"]} / {s["source"]}：{s.get("error")}' for s in failed[-5:]]
    lines+=['','## 结果状态','',
            '模型训练程序只读取拟合来源的标签。完成所有固定任务并冻结预测后，独立评估程序才读取校准和测试标签。',
            '当前进度计数和合成验收结果不属于论文中的性能提升证据。',
            '原始网格：6 模型 × 325 外层计划 × 20 次试验 × 3 折 = 117000 次内部训练；',
            '另有 315 个普通随机校准 XGBoost 对照（18900 次内部训练），合计 135900 次内部训练，另加最终拟合与分位数训练。',
            '后台作业位于 tmux；SSH 断开后继续，WSL 关闭或重启后需用启动脚本恢复。','',
            '训练日志：`/home/jt/projects/deep-learning/concrete-cp/logs/p3_training.log`。',
            '逐试验结果：`/home/jt/projects/deep-learning/concrete-cp/results/p3/`。','']
    summary=read(R/'results/p3_summary.json')
    if correcting:
        lines+=['## 输入预处理修正','',
                '原主网格 1950 任务已完成。E1 审计发现训练折无实测温度时，原实现会将测试温度异常放大。',
                '树模型结果保留；GP 与深度集成按同一参数网格重做 650 个任务。修正只用训练输入定义，不裁剪强度或删来源。',
                f'修正版：{supported_job.get("completed",0)}/650；普通随机校准补充对照：{random_job.get("completed",0)}/315。',
                '总工作计数包含原诊断运行和修正运行；原神经网络异常结果不作为发表证据。','']
    if (R/'results/e1_review_status.json').exists():
        lines+=['## 可查看的阶段结果','',
                '树模型 E1 阶段审阅与创新评估已生成，提前审阅的顺序偏离已记录。正式 E2 仍等待完整修正版。',
                '[结果与创新性评估](/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/结果与创新性评估_20261107.md)',
                '[英文阶段初稿](/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/英文论文初稿_E1已验证部分.md)','']
    if summary.get('status')=='completed':
        h=summary['H1']
        lines+=['## 已生成真实评估结果','',
                f'普通随机校准的来源平衡覆盖率：{h["coverage"]:.4f}；来源聚类区间 {h["bootstrap_95"]}。',
                '完整报告：`/home/jt/Documents/Codex/2026-11-04/files-mentioned-by-the-user-taskbook/outputs/Gate3_GPU预测与覆盖率报告.md`。','']
    content='\n'.join(lines)
    (R/'reports/progress.md').write_text(content)
    PUBLIC.mkdir(parents=True,exist_ok=True);(PUBLIC/'研究进度.md').write_text(content)
    d=dict(updated_at_utc=now,phase=research.get('phase'),driver_live=driver_live,complete_jobs=len(complete),
           total_jobs=total,attempted_trials=trials,failed_jobs=len(failed),running=running,hardware=hardware)
    (R/'results/progress.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    print(f'{now} jobs={len(complete)}/{total} trials={trials} active={len(running)} {hardware}',flush=True)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        render()
        if not args.watch:break
        time.sleep(20)
