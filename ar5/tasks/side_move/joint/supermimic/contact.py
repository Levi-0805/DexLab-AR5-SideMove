"""Contact-rich dynamics state and the absolute motor command used by PhysX."""

import hashlib

import torch
from torch.nn import functional as F

from ...stage1_probe import logic as push
from ...stage2_probe import logic as opening
from .adapter import Adapter, STATE_DIM, DELTA_DIM, matrix6, rotation_exp, rotation6
from .rewards import PhysicalRewards, open_state, push_state


class ContactAdapter(Adapter):
    state_dim = STATE_DIM + 3
    delta_dim = DELTA_DIM + 3

    def __init__(self, active_ids, limits, scale, arm_step=0.08, hand_step=0.08):
        super().__init__(active_ids, limits, scale)
        if min(arm_step, hand_step) <= 0:
            raise ValueError('Arm and hand target increments must be positive radians per control')
        self.absolute_policy = False
        self.step_limit = limits.new_tensor(([arm_step] * 7 + [hand_step] * 6) * 2)
        self.error_floor = torch.cat((self.error_floor, limits.new_tensor([0.005, 0.005, 0.1])))

    def capture(self, env, state=None):
        state = env.state() if state is None else state
        frame = super().capture(env, state)
        frame['s'] = torch.cat((frame['s'], state['support_x'], state['left_up_force'][:, None]), -1).detach()
        frame['target'] = env.base.targets.detach().clone()
        return frame

    def policy_action(self, frame, proposal):
        if self.absolute_policy:
            return proposal
        scale = self.scale[frame['stage']]
        prev = frame['target']
        delta = (proposal * scale - prev) / self.step_limit
        # Smooth slew limit with a nonzero derivative even far from the previous target.
        command = prev + self.step_limit * delta * torch.rsqrt(1 + delta.square())
        bounded = command.clamp(self.limits[:, 0], self.limits[:, 1]) / scale
        return torch.where((frame['stage'] < 2)[:, None], bounded, proposal)

    def integrate(self, state, delta):
        rotation = rotation_exp(delta[:, 95:98]) @ matrix6(state[:, 95:101])
        # Support centroids are signed coordinates. Pass the training gradient
        # through the zero floor so an underpredicted force can recover.
        raw = delta[:, 104:118]
        loads = raw + (raw.clamp_min(0) - raw).detach()
        upward = delta[:, 120:121]
        return torch.cat(
            (
                state[:, :95] + delta[:, :95],
                rotation6(rotation),
                state[:, 101:107] + delta[:, 98:104],
                loads,
                delta[:, 118:120],
                upward + (upward.clamp_min(0) - upward).detach(),
            ),
            -1,
        )


def fixture_rows(payload, stage, fold):
    """Keep every occurrence of one physical start in just one partition."""
    if fold == 'test':
        return torch.arange(len(payload['holdout'][stage]))
    buckets = {'train': range(8), 'model_validation': (8,), 'policy_validation': (9,)}
    if fold not in buckets:
        raise ValueError(f'Unknown fixture partition {fold}')
    heldout = {hashlib.sha256(row.numpy().tobytes()).digest() for row in payload['holdout'][stage]}
    rows = []
    for i, row in enumerate(payload['seeds'][stage]):
        digest = hashlib.sha256(row.numpy().tobytes()).digest()
        if digest not in heldout and int.from_bytes(digest[:4], 'little') % 10 in buckets[fold]:
            rows.append(i)
    if not rows:
        raise ValueError(f'Empty fixture partition {fold} for stage {stage}')
    return torch.tensor(rows, dtype=torch.long)


class ContactRewards(PhysicalRewards):
    def __init__(self, adapter, arms, coefficients, stability_weight):
        super().__init__(adapter, arms, coefficients)
        self.stability_weight = stability_weight

    def readout(self, stage, post, action, previous_aux):
        """Native forward predicates; continuous contact/velocity margins for backpropagation."""
        s = post['s']
        if stage == 0:
            state, qd = push_state(post, self.adapter, self.arms, action)
            state['finger_count'] = s[:, 109:111].round()
            pushed = previous_aux[:, 2].bool() | (s[:, 118] > 0.4)
            received = previous_aux[:, 3].bool() | (s[:, 108] > 0.5)
            hard = push.push_gate(state) & pushed & received
            dense = push.continuous_reward_v7(state, qd)[0]
            opened = None
            edge = state['com_edge']
            phase = ((edge + 0.14) / 0.15).clamp(0, 1)
            margins = [(edge - 0.008) / 0.035, (0.065 - edge) / 0.035]
        elif stage == 1:
            state, qd, opened, _ = open_state(
                post,
                self.adapter,
                self.arms,
                self.coefficients,
                previous_aux[:, 4],
                action,
                true_force=s[:, 123],
            )
            # Preserve the simulator's strict natural-opening tests in the forward pass.
            latch = previous_aux[:, 4].bool() | opening.natural_open(state)
            opened = latch.float() + (opened - opened.detach())
            state.update(
                finger_count=s[:, 109:111].round(), support_x=s[:, 121:123], natural_open_history=opened
            )
            hard = opening.success_gate(state, latch)
            zero = torch.zeros_like(opened)
            dense = opening.reward(state, qd, zero, zero)[0]
            phase = opened
            margins = [
                (s[:, 107] / state['weight'] - 0.07) / 0.07,
                (state['left_gap'] - 0.020) / 0.020,
                (0.065 - state['left_gap']) / 0.020,
                (0.10 - state['support_x'].abs().amax(-1)) / 0.05,
            ]
        else:
            raise ValueError('Contact predicate is defined for Push and Open')
        margins.extend(
            (
                (s[:, 108] / state['weight'] - 0.10) / 0.10,
                (0.08 - state['speed']) / 0.08,
                (0.5 - state['spin']) / 0.5,
                (2.0 - state['body_force']) / 2.0,
            )
        )
        margins = torch.stack(margins, -1)
        # Soft minimum over dimensionless margins. The rational tail retains a slope at large errors.
        margin = -torch.logsumexp(-margins, dim=-1)
        credit = (0.5 + 0.5 * margin / (1 + margin.abs())) * (0.15 + 0.85 * phase)
        return dense, opened, hard, credit

    def __call__(self, stage, post, action, previous_open):
        previous = post['aux'].clone()
        previous[:, 4] = previous_open
        dense, latch, _, _ = self.readout(stage, post, action, previous)
        return dense, latch

    def transition(self, stage, post, action, previous_aux):
        dense, opened, hard, credit = self.readout(stage, post, action, previous_aux)
        slope = credit - credit.detach()
        return dense + self.stability_weight * slope, opened, hard.float() + slope


def contact_loss(predicted, truth, context):
    """Normalize errors by native gate tolerances rather than global state variance."""
    weight = (context[:, 7] * 9.81).clamp_min(0.1)

    def features(s):
        return torch.cat(
            (
                s[:, 101:104] / 0.08,
                s[:, 104:107] / 0.5,
                s[:, 107:109] / (0.10 * weight[:, None]),
                s[:, 109:111],
                s[:, 121:123] / 0.05,
                s[:, 123:124] / (0.10 * weight[:, None]),
            ),
            1,
        )

    return F.smooth_l1_loss(features(predicted), features(truth), reduction='none').mean(-1)
