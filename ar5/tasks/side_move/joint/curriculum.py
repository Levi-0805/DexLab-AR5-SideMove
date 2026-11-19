"""Native, pre-success Push/Receive starts from successful training-bank trajectories."""
import hashlib
import json

import torch
from .state import STATE_DIM, DWELL

FAMILIES = ('left_contact', 'approach_edge', 'receiver_support')


def history(env, ids):
    b = env.base
    return torch.cat((env.start_pos[ids], env.goal_pos[ids], env.start_yaw[ids, None],
                      env.initial_right_z[ids, None], b.age[ids, None], b.dwell[ids, None],
                      b.had_push[ids, None], b.had_receive[ids, None]), dim=1).detach().cpu()


def restore_history(env, ids, rows):
    env.start_pos[ids] = rows[:, :3]
    env.goal_pos[ids] = rows[:, 3:6]
    env.start_yaw[ids] = rows[:, 6]
    env.initial_right_z[ids] = rows[:, 7]
    for field, column in [('age', 8), ('dwell', 9), ('had_push', 10), ('had_receive', 11)]:
        target = getattr(env.base, field)
        target[ids] = rows[:, column].to(target.dtype)


class PushStarts:
    def __init__(self, data, fraction, bank_hash):
        if data['parent_bank_sha256'] != bank_hash or data['source_split'] != 'train':
            raise ValueError('Push snapshots must come from the same training bank')
        if not 0 < fraction < 1:
            raise ValueError('Both original and curriculum starts are required')
        states, histories = data['states'], data['history']
        if states.shape != (len(histories), STATE_DIM) or histories.shape != (len(states), 12):
            raise ValueError('Invalid Push snapshot dimensions')
        if not torch.isfinite(states).all() or not torch.isfinite(histories).all():
            raise ValueError('Nonfinite Push snapshot')
        counts = torch.bincount(data['family'], minlength=len(FAMILIES))
        if len(counts) != len(FAMILIES) or not counts.all() or len(data['family']) != len(states):
            raise ValueError('Every Push snapshot needs a qualified physical family')
        if ((histories[:, 8] < 1) | (histories[:, 8] >= 600) |
            (histories[:, 9] < 0) | (histories[:, 9] >= DWELL[0])).any():
            raise ValueError('Push snapshot includes an expired or completed episode')
        self.states, self.history, self.fraction = states, histories, fraction
        self.families = [(data['family'] == i).nonzero().flatten() for i in range(len(FAMILIES))]

    def mix(self, batch, generator):
        states, stage, source, index, group = batch
        pushes = (stage == 0).nonzero().flatten()
        chosen = pushes[torch.rand(len(pushes), generator=generator) < self.fraction]
        family = torch.randint(len(self.families), (len(chosen),), generator=generator)
        for k, pool in enumerate(self.families):
            ids = chosen[family == k]
            rows = pool[torch.randint(len(pool), (len(ids),), generator=generator)]
            states[ids] = self.states[rows]
            source[ids], index[ids], group[ids] = -2, rows, k
        return chosen, self.history[index[chosen]]

def configure_push_starts(env, path, fraction, bank_hash, allowed_origins=None):
    if not path:
        raise ValueError('Supply the training Push curriculum bank')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if json.loads(path.with_suffix('.json').read_text())['sha256'] != digest:
        raise ValueError('Push bank checksum mismatch')
    data = torch.load(path, map_location='cpu', weights_only=False)
    if allowed_origins is not None:
        keep = torch.isin(data['training_start_indices'], allowed_origins)
        data = dict(data, **{k: data[k][keep] for k in ('states','history','family')})
    env.push_starts = PushStarts(data, fraction, bank_hash)
    return digest
