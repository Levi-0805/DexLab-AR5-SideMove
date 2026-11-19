"""Paired native episode estimates and validation-only candidate selection."""

import json
from pathlib import Path
import torch

METRICS = ('success', 'max_dwell', 'opened', 'max_bilateral', 'native_return')


def paired(plus, other, seed):
    if not torch.equal(plus['fixture'], other['fixture']):
        raise ValueError('Trial fixture IDs or order differ')
    generator = torch.Generator().manual_seed(seed)
    n = len(plus['fixture'])
    indices = torch.randint(n, (4000, n), generator=generator)
    result = {}
    for key in METRICS:
        diff = plus[key].double() - other[key].double()
        ci = diff[indices].mean(1).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64))
        result[key] = dict(mean=float(diff.mean()), ci95=ci.tolist())
    return result


def compare_trials(root, tags, seed):
    def read(name):
        path = Path(root) / name
        return json.loads((path / 'native.json').read_text()), torch.load(
            path / 'episodes.pt', map_location='cpu', weights_only=True
        )

    base, baseline_rows = read('base')
    groups = {}
    for tag in tags:
        fwd, a = read(tag + '-1')
        rev, b = read(tag + '--1')
        for key in (
            'initial_physics_sha256',
            'fixture_sha256',
            'parent_sha256',
            'bank_sha256',
            'fold',
            'seed',
            'worlds',
        ):
            if not (base[key] == fwd[key] == rev[key]):
                raise ValueError(f'Native paired experiment differs in {key}')
        settings = (
            ('controller',)
            if base.get('controller') == 'absolute_parent'
            else ('controller', 'arm_step_rad', 'hand_step_rad')
        )
        for key in settings:
            if not (base.get(key) == fwd.get(key) == rev.get(key)):
                raise ValueError(f'Native paired controllers differ in {key}')
        if (fwd['sign'], base['sign'], rev['sign']) != (1, 0, -1) or fwd['candidate_sha256'] != rev[
            'candidate_sha256'
        ]:
            raise ValueError('Directions do not refer to one matched candidate')
        groups[tag] = dict(
            forward=fwd, reverse=rev, vs_base=paired(a, baseline_rows, seed), vs_reverse=paired(a, b, seed)
        )
    return dict(baseline=base, arms=groups)


def select_validation(report):
    if report['baseline']['fold'] != 'policy_validation':
        raise ValueError('Use the policy-validation fold for selecting a candidate')

    def rank(item):
        _, row = item
        f = row['forward']
        lower = min(row[name]['native_return']['ci95'][0] for name in ('vs_base', 'vs_reverse'))
        return f['successes'], f['gate_ever'], f['mean_dwell'], lower

    return max(report['arms'].items(), key=rank)[0]
