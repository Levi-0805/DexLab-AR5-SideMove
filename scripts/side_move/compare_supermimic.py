"""Compare throughput separately from native time-to-success (standard library only)."""
import argparse
import json
from pathlib import Path
import statistics


def rows(path):
    path = Path(path) / 'metrics.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def timeline(records):
    """Reconstruct active runtime when legacy PPO restarts its elapsed counter."""
    result = {}; offset = previous = 0.
    for row in records:
        value = row['elapsed']
        if value < previous: offset += previous
        result[row['iteration']] = offset + value
        previous = value
    return result


def native_scores(path, records):
    times = timeline(records); evaluations = []
    for file in sorted(Path(path).glob('chain-*.json'), key=lambda p:int(p.stem.split('-')[-1])):
        report = json.loads(file.read_text()); iteration = int(file.stem.split('-')[-1])
        # New reports measure through evaluation completion. Legacy metrics were
        # written before the current evaluation and thus give only a lower bound.
        exact = 'elapsed' in report
        evaluations.append(dict(iteration=iteration, successes=report['successes'],
            candidates=report['candidates'], success_rate=report['success_rate'],
            elapsed_seconds=report.get('elapsed', times.get(iteration)),
            timing='includes evaluation completion' if exact else 'legacy pre-evaluation lower bound'))
    return evaluations


def summary(path):
    records = rows(path)
    manifest_file = Path(path) / 'manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    config = manifest.get('config', {})
    real_control_steps = config.get('collect_steps', config.get('horizon'))
    real_transitions = (manifest.get('num_envs', config.get('num_envs', 0)) * real_control_steps
                        if real_control_steps else None)
    learning = [row for row in records if not row.get('warmup', False) and
                ('imagined_transitions' not in row or row['imagined_transitions'] > 0)]
    steady = learning[1:] if len(learning) > 1 else learning
    evaluations = native_scores(path, records)
    result = dict(path=str(path), logged_updates=len(records), learning_updates=len(learning),
                  median_update_seconds=statistics.median(row['seconds'] for row in steady) if steady else None,
                  last_iteration=records[-1]['iteration'] if records else None,
                  active_elapsed_seconds=timeline(records).get(records[-1]['iteration']) if records else None,
                  real_control_steps_per_update=real_control_steps,
                  real_transitions_per_update=records[-1].get('real_transitions', real_transitions) if records else real_transitions,
                  imagined_transitions_per_update=records[-1].get('imagined_transitions') if records else None,
                  last_native_chain=evaluations[-1] if evaluations else None,
                  best_native_chain=max(evaluations, key=lambda x:x['success_rate']) if evaluations else None,
                  first_pass={})
    for target in (.95, .99):
        result['first_pass'][str(target)] = next((r for r in evaluations if r['success_rate'] >= target), None)
    if steady and 'collect_seconds' in steady[0]:
        for key in ('collect_seconds', 'model_seconds', 'policy_seconds', 'wm_val_dense_reward_rmse'):
            result['median_' + key] = statistics.median(row[key] for row in steady)
    return result


def compare(ppo, trial, reference=None):
    ppo, trial = summary(ppo), summary(trial)
    historical = summary(reference) if reference else ppo
    result = dict(ppo_timing=ppo, world_model=trial, ppo_convergence_reference=historical,
        interpretation='Update durations use different real/imagination budgets; only native time-to-success establishes convergence speed.',
        convergence_speedup={})
    for target in (.95, .99):
        old, new = historical['first_pass'][str(target)], trial['first_pass'][str(target)]
        result['convergence_speedup'][str(target)] = (
            old['elapsed_seconds'] / new['elapsed_seconds']
            if old and new and old['elapsed_seconds'] is not None and new['elapsed_seconds'] else None)
    result['improved_convergence_established'] = any(value is not None and value > 1 for value in result['convergence_speedup'].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppo', type=Path, required=True)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--ppo-reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.ppo, args.trial, args.ppo_reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.tmp'); tmp.write_text(json.dumps(result, indent=2) + '\n'); tmp.replace(args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
