"""Archive exact milestone checkpoints and analyze completed native evaluations.

Read-only with respect to the learner. Reports never substitute a newer policy
for a missing milestone and never treat a training success rate as held-out
performance. This watcher requires no CUDA context or third-party packages.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

STAGES = ('推箱与承接', '开手与插入', '抬升', '保持')


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(wins, count):
    if count <= 0 or not 0 <= wins <= count:
        raise ValueError('Invalid evaluation counts')
    z = 1.959963984540054
    rate = wins / count
    denominator = 1 + z*z/count
    center = (rate + z*z/(2*count)) / denominator
    radius = z*math.sqrt(rate*(1-rate)/count + z*z/(4*count*count))/denominator
    return max(0., center-radius), min(1., center+radius)


def score_row(row):
    wins, count = int(row['successes']), int(row['candidates'])
    low, high = wilson(wins, count)
    return dict(successes=wins, candidates=count, rate=wins/count, wilson95=[low, high])


def analyze(records, skill, noisy, chain, iteration, interval, previous=None):
    window = [r for r in records if iteration-interval < r['iteration'] <= iteration]
    if not window or window[-1]['iteration'] != iteration:
        raise ValueError('Milestone training metrics are incomplete')
    if len({r['iteration'] for r in window}) != len(window):
        raise ValueError('Duplicate update records; do not silently double count samples')
    last = window[-1]
    stages = []
    for k, name in enumerate(STAGES):
        key = str(k)
        row = dict(name=name, deterministic=score_row(skill['stages'][key]),
                   noisy=score_row(noisy['stages'][key]),
                   training_rolling_success=last['stages'][key]['rolling_success'],
                   training_rolling_episodes=last['stages'][key]['rolling_episodes'])
        for field in ('reward_mean', 'actor_lr', 'kl_mean', 'rollout_fraction'):
            values = [r['stages'][key][field] for r in window if field in r['stages'][key]]
            row[field+'_window_mean'] = sum(values)/len(values) if values else None
        row['actor_rollbacks_window'] = sum(r['stages'][key].get('actor_rollbacks', 0) for r in window)
        row['actor_early_stop_updates_window'] = sum(bool(r['stages'][key].get('actor_early_stopped')) for r in window)
        if previous is not None:
            row['deterministic_delta_pp'] = 100*(row['deterministic']['rate'] - previous['stages'][k]['deterministic']['rate'])
        stages.append(row)
    chain_score = score_row(chain)
    chain_score['failures'] = chain.get('failures')
    chain_score['timeouts_or_unfinished'] = (chain_score['candidates']-chain_score['successes']-chain['failures']
                                            if 'failures' in chain else None)
    if previous is not None:
        chain_score['delta_pp'] = 100*(chain_score['rate'] - previous['chain']['rate'])
    validity = []
    for label, evaluation in (('skills', skill), ('noisy', noisy), ('chain', chain)):
        if evaluation.get('object_write_attempts') != 0:
            validity.append(label + ': object-write audit failed or missing')
        error = evaluation.get('training_state_restore_max_error', math.inf)
        if not math.isfinite(error) or error > 5e-5:
            validity.append(label + ': physical state restoration check failed or missing')
    if any(not math.isfinite(r['seconds']) or r['seconds'] <= 0 for r in window):
        validity.append('Non-finite or non-positive training duration')
    for r in window:
        for s in r['stages'].values():
            if any(not math.isfinite(v) for v in s.values() if isinstance(v, float)):
                validity.append('Non-finite training statistic')
                break
    weakest = min(range(4), key=lambda k: stages[k]['deterministic']['rate'])
    weakest_stages = [k for k in range(4) if stages[k]['deterministic']['rate']==stages[weakest]['deterministic']['rate']]
    entered = chain.get('entered', [])
    completions = chain.get('stage_completions', [])
    conditional = [done/count if count else None for count, done in zip(entered, completions)]
    active = [k for k, rate in enumerate(conditional) if rate is not None]
    bottleneck = min(active, key=lambda k: conditional[k]) if active else None
    rollout_seconds = sum(r['seconds'] for r in window)
    # elapsed and episode counters reset on resume; never subtract them across
    # restart boundaries or present such a subtraction as a performance drop.
    return dict(iteration=iteration, samples=last['samples'], window_updates=len(window),
                rollout_optimizer_seconds=rollout_seconds,
                mean_update_seconds=rollout_seconds/len(window),
                gpu_free_mb_min=min(r['gpu_free_mb'] for r in window),
                valid=not validity, validity_issues=sorted(set(validity)),
                stages=stages, chain=chain_score, chain_entered=entered,
                chain_completions=completions, chain_conditional_success=conditional,
                weakest_heldout_stage=weakest, weakest_heldout_stages=weakest_stages, chain_bottleneck_stage=bottleneck,
                interpretation='Held-out start distribution only; no real-robot validation')


def percentage(value):
    return f'{100*value:.1f}%'


def render(report, final_update):
    n = report['iteration']
    chain = report['chain']
    lines = [f'# SideMove 联合训练：第 {n} 轮简报', '',
             f"累计采样 **{report['samples']:,}** 步；本段覆盖 {report['window_updates']} 轮。",
             f"完整动作链留出测试：**{chain['successes']}/{chain['candidates']}（{percentage(chain['rate'])}）**，"
             f"Wilson 95% 区间 {percentage(chain['wilson95'][0])}–{percentage(chain['wilson95'][1])}。", '',
             '| 阶段 | 留出确定性策略 | 留出带训练噪声 | 训练滚动成功率 | 相比上次简报 |',
             '|---|---|---|---|---|']
    for s in report['stages']:
        a, b = s['deterministic'], s['noisy']
        delta = f"{s['deterministic_delta_pp']:+.1f} 个百分点" if 'deterministic_delta_pp' in s else '首次简报'
        lines.append(f"| {s['name']} | {a['successes']}/{a['candidates']} ({percentage(a['rate'])}) | "
                     f"{b['successes']}/{b['candidates']} ({percentage(b['rate'])}) | "
                     f"{percentage(s['training_rolling_success'])}，{s['training_rolling_episodes']} 回合 | {delta} |")
    lines += ['', '## 成果与瓶颈', '']
    if not report['valid']:
        lines += ['**有效性检查未通过，不能据此宣布任务成功。**', *['- '+v for v in report['validity_issues']]]
    elif chain['successes'] == 0:
        lines.append('这批留出测试尚未观察到完整四阶段连续成功；阶段训练或奖励改善不能替代完整链成功。')
    elif chain['successes'] < chain['candidates']:
        lines.append('已在这批留出起点上观察到完整动作链成功，但仍有失败，尚不能视为稳定完成任务。')
    else:
        lines.append('这批留出起点全部完成完整动作链；样本规模有限，不能据此宣称真实成功率为 100% 或真机可用。')
    weakest = report['stages'][report['weakest_heldout_stage']]
    weakest_names='、'.join(report['stages'][k]['name'] for k in report['weakest_heldout_stages'])
    lines.append(f"独立阶段留出测试中，最低成功率出现在 **{weakest_names}**：{percentage(weakest['deterministic']['rate'])}。")
    if chain['failures'] is not None:
        lines.append(f"完整链测试中触发失败条件 {chain['failures']} 次，超时或未完成 {chain['timeouts_or_unfinished']} 次。")
    k = report['chain_bottleneck_stage']
    if k is not None:
        lines.append(f"连续链路中，在实际进入过的阶段里，**{STAGES[k]}** 的条件完成率最低："
                     f"{report['chain_completions'][k]}/{report['chain_entered'][k]}。没有进入的后续阶段不能按零能力解释。")
    lines.append(f"链路各阶段进入数：{report['chain_entered']}；完成数：{report['chain_completions']}。")
    gaps = [s['deterministic']['rate']-s['noisy']['rate'] for s in report['stages']]
    if max(gaps) >= .15:
        k = max(range(4), key=lambda j: gaps[j])
        lines.append(f"{STAGES[k]} 的带噪声评估比确定性评估低 {100*gaps[k]:.1f} 个百分点，提示对探索扰动较敏感；这不是因果结论。")
    if 'delta_pp' in chain:
        lines.append(f"完整链成功率相比上次简报变化 {chain['delta_pp']:+.1f} 个百分点；重复使用同一留出集，不把该差值当作独立显著性检验。")
    lines += ['', '## 学习稳定性与运行', '',
              f"本段采样及 PPO 更新合计 {report['rollout_optimizer_seconds']/3600:.2f} 小时，平均每轮 {report['mean_update_seconds']:.1f} 秒；不含评估、初始化与重启时间。",
              f"本段记录的最低空闲显存为 {report['gpu_free_mb_min']:.0f} MiB。", '',
              '| 阶段 | 平均奖励（非成功率） | 平均 KL | 平均 actor 学习率 | KL 提前停止轮数 | 回退次数 |',
              '|---|---|---|---|---|---|']
    for s in report['stages']:
        def value(key):
            v = s[key]
            return f'{v:.4g}' if v is not None else '无数据'
        lines.append(f"| {s['name']} | {value('reward_mean_window_mean')} | {value('kl_mean_window_mean')} | "
                     f"{value('actor_lr_window_mean')} | {s['actor_early_stop_updates_window']} | {s['actor_rollbacks_window']} |")
    lines += ['', '## 后续判断', '',
              f"优先核查 {weakest['name']} 的失败轨迹、接触载荷和触发的终止条件，再决定是否调整课程或控制参数。仅凭成功率不能定位具体物理原因。",
              '未自动修改学习率、奖励、PD 或成功门槛。' +
              (f'首轮 {final_update} 轮预算已结束，保存最终检查点；下一轮训练需另行决定。' if n == final_update else f'按既定配置继续到累计 {final_update} 轮。'), '',
              '## 证据与范围', '',
              '- 同目录保存该轮检查点、原始确定性/带噪声/完整链评估、JSON 分析和 SHA256 来源记录。',
              '- 训练滚动统计会受采样分布与断点恢复影响，只作为诊断；主要成果依据留出测试。',
              '- 留出集有限且反复使用，区间仅描述这批起点的抽样不确定性，不代表真机泛化。',
              '- 当前仿真采用理想关节摩擦补偿残余；自碰撞关闭，手部动力学尚未辨识，保留 40% Push 课程，起点与课程状态已在新物理配置下重新测量。', '']
    return '\n'.join(lines)


def archive_checkpoint(run, destination, iteration):
    target = destination/'checkpoint.pt'
    if target.exists():
        return True
    source = run/f'model-{iteration}.pt'
    if not source.exists():
        return False
    destination.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    atomic_json(destination/'checkpoint.json', dict(iteration=iteration, source=source.name, sha256=digest(target)))
    return True


def tick(run, interval=500, final_update=1500, notify=False):
    if not (run/'status.json').exists():
        return False
    progress = read_json(run/'status.json')
    for milestone in range(interval, final_update+1, interval):
        if progress['iteration'] < milestone:
            break
        destination = run/'briefs'/f'update-{milestone}'
        # Copy immediately at the boundary, before the learner's two-snapshot
        # rotation, but wait for all three evaluations before writing analysis.
        archive_checkpoint(run, destination, milestone)
        if (destination/'report.json').exists():
            continue
        sources = [run/f'eval-{milestone}.json', run/f'eval-noisy-{milestone}.json', run/f'chain-{milestone}.json']
        if not all(p.exists() for p in sources):
            continue
        records = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines() if line.strip()]
        previous_path = run/'briefs'/f'update-{milestone-interval}'/'report.json'
        previous = read_json(previous_path) if previous_path.exists() else None
        report = analyze(records, *(read_json(p) for p in sources), milestone, interval, previous)
        report.update(generated_at=datetime.now(timezone.utc).isoformat(), checkpoint_archived=(destination/'checkpoint.pt').exists())
        if not report['checkpoint_archived']:
            report['validity_issues'].append('Exact milestone checkpoint was not archived; do not substitute a newer checkpoint')
            report['valid'] = False
        destination.mkdir(parents=True, exist_ok=True)
        for source in sources:
            shutil.copyfile(source, destination/source.name)
        manifest = run/'manifest.json'
        shutil.copyfile(manifest, destination/'manifest.json')
        atomic_json(destination/'provenance.json', dict(
            files={p.name:digest(p) for p in [*sources, manifest]}, reporter_sha256=digest(Path(__file__))))
        temporary = destination/'brief.tmp'
        temporary.write_text(render(report, final_update))
        temporary.replace(destination/'brief.md')
        atomic_json(destination/'report.json', report)
        print(f'BRIEF_READY update={milestone} path={destination / "brief.md"}', flush=True)
        if notify and shutil.which('notify-send'):
            try:
                subprocess.run(['notify-send', 'SideMove 训练简报', f'第 {milestone} 轮评估完成。简报：{destination / "brief.md"}'], check=False, timeout=10)
            except (OSError, subprocess.TimeoutExpired) as error:
                print(f'Notification unavailable: {error}; report is saved', flush=True)
    completed = [n for n in range(interval, final_update+1, interval) if (run/'briefs'/f'update-{n}'/'report.json').exists()]
    complete = len(completed) == final_update//interval
    atomic_json(run/'briefs'/'watcher_status.json', dict(updated_at=datetime.now(timezone.utc).isoformat(),
        learner_iteration=progress['iteration'], milestones=completed, complete=complete, final_update=final_update))
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=500)
    parser.add_argument('--final-update', type=int, default=1500)
    parser.add_argument('--poll-seconds', type=float, default=30.)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--notify', action='store_true')
    args = parser.parse_args()
    if args.interval <= 0 or args.final_update <= 0 or args.final_update % args.interval or args.poll_seconds <= 0:
        parser.error('Use positive polling and an exact positive milestone budget')
    while True:
        if tick(args.run, args.interval, args.final_update, args.notify) or not args.watch:
            return
        if (args.run/'error.json').exists():
            raise RuntimeError('Learner error detected; inspect error.json before continuing')
        if (args.run/'exit.json').exists() and read_json(args.run/'exit.json')['iteration'] < args.final_update:
            raise RuntimeError('Learner stopped before the requested budget; existing reports are preserved')
        time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
