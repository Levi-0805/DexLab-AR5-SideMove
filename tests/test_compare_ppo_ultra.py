import json

import pytest

from scripts.side_move.compare_ppo_ultra import compare


def test_comparison_requires_same_native_endpoint_and_initial_conditions(tmp_path):
    def write(path, value):
        path.write_text(json.dumps(value)+'\n')

    arms = [tmp_path/'control', tmp_path/'hybrid']
    for index, arm in enumerate(arms):
        arm.mkdir()
        config = dict(seed=17, horizon=64, push_start_fraction=.4)
        if index:
            config['push_bptt'] = {'horizon':6}
        write(arm/'manifest.json', dict(config=config, gpu='4090', num_envs=4096, bank_sha256='base',
              push_starts_sha256='push', observation_dim=165, physics_hz=300, control_hz=50))
        write(arm/'fresh-start-proof.json', dict(random_actor_and_critic=True,samples=0,initial_private_model_sha256=['a']*4))
        write(arm/'metrics.jsonl',dict(iteration=100,samples=26214400,elapsed=200-40*index,seconds=16+index))
        reports = arm/'external-evaluations'
        reports.mkdir()
        write(reports/'chain-100.json',dict(iteration=100,samples=26214400,snapshot_sha256='model',
              bank_sha256='base',object_write_attempts=0,action_mode='deterministic mean',seed=200017,
              candidates=256,successes=254-index))
    assert compare(*arms)['chain_99']['control_over_bptt_time'] is None
    path = arms[1]/'external-evaluations/chain-100.json'
    report = json.loads(path.read_text())
    report['successes'] = 254
    write(path,report)
    result = compare(*arms)
    assert result['chain_99']['control_over_bptt_time'] == 1.25
    assert result['median_seconds_per_update'] == dict(control=16., bptt=17.)
    report['seed'] += 1
    write(path,report)
    with pytest.raises(ValueError, match='held-out starts'):
        compare(*arms)
