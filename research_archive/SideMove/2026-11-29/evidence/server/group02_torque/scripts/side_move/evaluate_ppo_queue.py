"""Score the learner's immutable snapshots on a separate GPU using a shared output directory."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def policies(run):
    return sorted((run/'evaluation-queue').glob('policy-*.pt'), key=lambda path: int(path.stem.split('-')[1]))


def score(run, snapshot, device):
    step = int(snapshot.stem.split('-')[1])
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    reports = run/'external-evaluations'
    reports.mkdir(exist_ok=True)
    validator = Path(__file__).with_name('validate_ppo_snapshot.py')
    for kind, count in [('skills', 2048), ('chain', 256), ('noisy', 4096)]:
        target = reports/f'{kind}-{step}.json'
        if target.exists() and json.loads(target.read_text()).get('snapshot_sha256') == digest:
            continue
        with (reports/f'{kind}-{step}.log').open('a') as log:
            subprocess.run([sys.executable, str(validator), '--headless', '--device', device,
                            '--checkpoint', str(snapshot), '--kind', kind, '--num-envs', str(count),
                            '--output', str(target)], stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((reports/f'chain-{step}.json').read_text())


def watch(run, device, once):
    with (run/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen = set()
        while True:
            queue = policies(run)
            for snapshot in queue:
                if snapshot in seen:
                    continue
                chain = score(run, snapshot, device)
                seen.add(snapshot)
                if chain['candidates'] == 256 and chain['success_rate'] >= .99:
                    marker = run/'first-chain-99.json'
                    tmp = marker.with_suffix('.tmp')
                    tmp.write_text(json.dumps(chain, indent=2) + '\n')
                    tmp.replace(marker)
                    return
            if once or ((run/'exit.json').exists() and policies(run) == queue):
                return
            time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Training output as seen from the evaluation host')
    parser.add_argument('--device', default='cuda:0', help='GPU on the evaluation host')
    parser.add_argument('--once', action='store_true', help='Process currently available snapshots and exit')
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    watch(args.run, args.device, args.once)
