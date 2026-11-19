"""Push and Open rewards evaluated on the world model's predicted physical state."""
import torch

from ...stage1_probe import logic as push
from ...stage2_probe import logic as opening
from .adapter import matrix6, straight_gate


def force_features(state, weight):
    loads = state[:, [107, 108, 111, 112, 113, 114, 117, 118]] / weight[:, None]
    return torch.cat((torch.ones_like(weight[:, None]), loads.clamp(0, 5)), dim=-1)


def physical_state(frame, adapter, arms, action):
    s, table = frame['s'], frame['c']
    q, qd = s[:, adapter.ids], s[:, 46 + adapter.ids]
    poses, speeds = [], []
    for arm_index, arm in enumerate(arms):
        joints = slice(13 * arm_index, 13 * arm_index + 7)
        pose, jacobian = arm.fk_jac(q[:, joints])
        twist = (jacobian @ qd[:, joints, None]).squeeze(-1)
        speeds.append(torch.cat((twist[:, :3], push.FINGER_LEVER * twist[:, 3:]), -1).norm(dim=-1))
        poses.append(pose)
    rotation, pos = matrix6(s[:, 95:101]), s[:, 92:95]
    raw = action * adapter.scale[frame['stage']]
    excess = (raw - raw.clamp(adapter.limits[:, 0], adapter.limits[:, 1])).abs()
    state = dict(pos=pos, height=table[:, 2] + .10, weight=table[:, 7] * 9.81,
                 com_edge=table[:, 1] - .320 - pos[:, 1], x_error=pos[:, 0] - (table[:, 0] - .1525),
                 yaw=torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]),
                 speed=s[:, 101:104].norm(dim=-1), spin=s[:, 104:107].norm(dim=-1),
                 bottom_load=s[:, 107:109], platform_load=s[:, 117], left_push=s[:, 118],
                 hand_table_force=s[:, 115:117], arm_table_force=s[:, 119], body_force=s[:, 120],
                 contact_speed=torch.stack(speeds, 1), command_limit_excess=excess)
    return state, rotation, torch.stack(poses, 1), qd


def push_state(frame, adapter, arms, action):
    state, rotation, _, qd = physical_state(frame, adapter, arms, action)
    state.update(stage1_start_y=frame['c'][:, 1], stage1_span=.345,
                 stage1_x_error=state['x_error'], center_height_error=state['pos'][:, 2] - (state['height'] + .0625),
                 tilt=torch.atan2(rotation[:, :2, 2].norm(dim=-1), rotation[:, 2, 2]))
    return state, qd


def reconstruct_push(frame, adapter, arms, action):
    state, qd = push_state(frame, adapter, arms, action)
    return push.continuous_reward_v7(state, qd)[0]


def open_state(frame, adapter, arms, coefficients, previous_open, action, true_force=None):
    state, rotation, poses, qd = physical_state(frame, adapter, arms, action)
    s, pos, weight = frame['s'], state['pos'], state['weight']
    gap = pos[:, 2] + .32 * rotation[:, 2, 1] - .0625 * rotation[:, 2, 2] - state['height']
    roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
    _, _, reach, angles = opening.geometry(pos, rotation, poses[:, :, :3, 3], poses[:, :, :3, :3], gap)
    right_down = frame['ref'][:, 7] - poses[:, 1, 2, 3]
    upward = true_force
    if upward is None:
        upward = weight * (force_features(s, weight) @ coefficients).clamp_min(0)
    margins = torch.stack(((gap - .018) / .004, (roll - .04) / .012, (right_down - .010) / .003,
                           (s[:, 108] / weight - .10) / .025, (s[:, 117] / weight - .10) / .025,
                           (.10 - upward / weight) / .025, (.03 - s[:, 107] / weight) / .01), -1)
    opened = 1 - (1 - previous_open) * (1 - straight_gate(margins, 1.).prod(-1))
    state.update(left_gap=gap, roll=roll, hand_orientation_error=angles, reach=reach,
                 natural_open_history=opened, right_down=right_down, left_up_force=upward)
    state['tilt'] = torch.atan2(rotation[:, :2, 2].norm(dim=-1), rotation[:, 2, 2])
    return state, qd, opened, poses


def reconstruct_open(frame, adapter, arms, coefficients, previous_open, action, true_force=None):
    state, qd, opened, poses = open_state(frame, adapter, arms, coefficients, previous_open, action, true_force)
    zero = torch.zeros_like(opened)
    return opening.reward(state, qd, zero, zero)[0], opened, poses[:, :, :3, 3]


class PhysicalRewards:
    def __init__(self, adapter, arms, coefficients):
        self.adapter, self.arms = adapter, arms
        self.coefficients = adapter.limits.new_tensor(coefficients)

    def __call__(self, stage, post, action, previous_open):
        if stage == 0:
            return reconstruct_push(post, self.adapter, self.arms, action), None
        if stage == 1:
            reward, latch, _ = reconstruct_open(post, self.adapter, self.arms, self.coefficients,
                                                previous_open, action)
            return reward, latch
        raise ValueError('Physical reward reconstruction is defined for Push and Open')
