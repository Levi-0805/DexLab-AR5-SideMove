import hashlib
import json
from pathlib import Path

from scripts.side_move import evaluate_ppo_queue as worker


def test_queue_resumes_partial_snapshot_and_stops_at_native_chain_threshold(tmp_path, monkeypatch):
    queue = tmp_path/'evaluation-queue'
    queue.mkdir()
    reports = tmp_path/'external-evaluations'
    reports.mkdir()
    for step in (1, 100, 200):
        (queue/f'policy-{step}.pt').write_bytes(str(step).encode())
    digest = hashlib.sha256(b'1').hexdigest()
    (reports/'skills-1.json').write_text(json.dumps({'snapshot_sha256':digest}))
    calls = []

    def evaluate(args, **kwargs):
        kind = args[args.index('--kind')+1]
        snapshot = Path(args[args.index('--checkpoint')+1])
        step = int(snapshot.stem.split('-')[1])
        count = int(args[args.index('--num-envs')+1])
        calls.append((step, kind, count))
        result = dict(iteration=step, snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                      candidates=count, success_rate=254/256 if step==100 and kind=='chain' else 0.)
        Path(args[args.index('--output')+1]).write_text(json.dumps(result))

    monkeypatch.setattr(worker.subprocess, 'run', evaluate)
    worker.watch(tmp_path, 'cuda:0', once=True)
    assert calls == [(1,'chain',256),(1,'noisy',4096),(100,'skills',2048),(100,'chain',256),(100,'noisy',4096)]
    assert json.loads((tmp_path/'first-chain-99.json').read_text())['iteration'] == 100
    calls.clear()
    worker.watch(tmp_path, 'cuda:0', once=True)
    assert not calls
