"""Compare equal-sample Push and chain milestones for the same-GPU PPO Ultra experiment."""
import argparse
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def timings(run):
    rows = {}
    previous = offset = 0.
    with (run/'metrics.jsonl').open() as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n'):
                    break
                raise
            step = row['iteration']
            if step in rows:
                raise ValueError(f'{run} has overlapping training segments at update {step}')
            if row['elapsed'] < previous:
                offset += previous
            previous = row['elapsed']
            rows[step] = (row['samples'], offset+previous, row['seconds'])
    return rows


def measurements(run, manifest, times):
    points = {}
    for file in (run/'external-evaluations').glob('*.json'):
        kind = file.stem.split('-')[0]
        if kind not in ('skills','chain'):
            continue
        report = read(file)
        step = report['iteration']
        if (report['bank_sha256'] != manifest['bank_sha256'] or report['object_write_attempts']
                or report['action_mode'] != 'deterministic mean' or step not in times
                or report['samples'] != times[step][0]):
            raise ValueError(f'Mismatched native evaluation {file}')
        expected_seed = manifest['config']['seed'] + (200000 if kind == 'chain' else 100000)
        if report['seed'] != expected_seed:
            raise ValueError(f'Unexpected held-out starts in {file}')
        row = points.setdefault(step, dict(iteration=step, samples=times[step][0], learner_seconds=times[step][1],
                                          snapshot_sha256=report['snapshot_sha256']))
        if row['snapshot_sha256'] != report['snapshot_sha256']:
            raise ValueError(f'Different snapshots at update {step}')
        if kind == 'chain':
            if report['candidates'] != 256:
                raise ValueError(f'Expected 256 chain starts in {file}')
            row['chain_successes'] = report['successes']
        else:
            stages = [report['stages'][str(k)] for k in range(4)]
            if any(v['candidates'] != 512 for v in stages):
                raise ValueError(f'Expected 512 unique starts per stage in {file}')
            row.update(skill_successes=[v['successes'] for v in stages], push_progress=stages[0]['mean_max_progress'])
    return [points[i] for i in sorted(points)]


def compare(control, bptt):
    runs = (control, bptt)
    manifests = [read(r/'manifest.json') for r in runs]
    left, right = manifests
    if left['config'].get('push_bptt') or not right['config'].get('push_bptt'):
        raise ValueError('Expected a plain PPO Ultra control and a Push BPTT treatment')
    for key in ('gpu','num_envs','bank_sha256','push_starts_sha256','observation_dim','physics_hz','control_hz'):
        if left[key] != right[key]:
            raise ValueError(f'Paired runs differ in {key}')
    configs = [{k:v for k,v in m['config'].items() if k!='push_bptt'} for m in manifests]
    if configs[0] != configs[1]:
        raise ValueError('The native training configurations differ')
    proofs = [read(r/'fresh-start-proof.json') for r in runs]
    for proof in proofs:
        if not proof['random_actor_and_critic'] or proof['samples']:
            raise ValueError('Comparing cold starts requires original initialization receipts')
    if proofs[0]['initial_private_model_sha256'] != proofs[1]['initial_private_model_sha256']:
        raise ValueError('Initial private policies differ')
    times = [timings(run) for run in runs]
    common = sorted(times[0].keys() & times[1].keys())
    points = [measurements(r,m,t) for r,m,t in zip(runs,manifests,times)]
    result = dict(gpu=left['gpu'], seed=configs[0]['seed'], samples_per_update=left['num_envs']*configs[0]['horizon'],
                  common_updates=len(common), points=dict(control=points[0],bptt=points[1]))
    if common:
        result['median_seconds_per_update'] = {name:statistics.median(t[i][2] for i in common)
                                               for name,t in zip(('control','bptt'),times)}
    for key,criterion in [('first_push',lambda row:row.get('skill_successes',[0])[0]>0),
                          ('chain_99',lambda row:row.get('chain_successes',0)>=254)]:
        milestones = [next((row for row in arm if criterion(row)),None) for arm in points]
        a,b = milestones
        result[key] = dict(control=a,bptt=b,control_over_bptt_time=a['learner_seconds']/b['learner_seconds'] if a and b else None,
                           control_over_bptt_samples=a['samples']/b['samples'] if a and b else None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--bptt', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    message = json.dumps(compare(args.control,args.bptt),indent=2)+'\n'
    if args.output:
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(message)
        tmp.replace(args.output)
    else:
        print(message, end='')
