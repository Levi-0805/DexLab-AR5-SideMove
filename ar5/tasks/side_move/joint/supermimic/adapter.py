"""Explicit physical coordinates and a compact, stage-routed actor contract.

No simulator import is needed here. The only simulator-facing method is capture.
World-model states retain all 46 joints, including loaded mimic deflections.
Actor inputs omit FK poses, duplicate goal vectors, motor targets (the controller
is stateless), irrelevant process flags, and the policy's constant stage one-hot.
"""
import math
import torch
from torch.nn import functional as F

from ..state import DWELL, SECONDS
from ...stage1_probe.logic import command_limit_cost


CONTACT_FIELDS = (('bottom_load', 2), ('finger_count', 2), ('palm_load', 2),
                  ('thumb_side_load', 2), ('hand_table_force', 2),
                  ('platform_load', 1), ('left_push', 1),
                  ('arm_table_force', 1), ('body_force', 1))
CONTACT_DIM = sum(width for _, width in CONTACT_FIELDS)
PHYSICAL_DIM = 107
STATE_DIM = PHYSICAL_DIM + CONTACT_DIM
DELTA_DIM = 104 + CONTACT_DIM
AUX_DIM = 157  # age, dwell, push/receive/open histories, hold elapsed/gap, 150 samples
CONTEXT_DIM = 13  # table pose wxyz (7), actual DR (6)
REFERENCE_DIM = 8  # entry xyz, goal xyz, entry yaw, entry right palm z
OBS_DIM = 93  # internal union; networks receive only their stage's subset
POLICY_INDICES = (tuple(range(83)) + (83, 84), tuple(range(83)) + (85, 90),
                  tuple(range(83)) + (86, 87, 88, 89),
                  tuple(range(83)) + (86, 87, 88, 89, 91, 92))
POLICY_DIMS = tuple(map(len, POLICY_INDICES))
OBS_SCHEMA = dict(joint_position=26, joint_velocity=26, box_relative_table=3,
                  box_rotation_columns=6, box_velocity=6, contact=14,
                  skill_clock=1, dwell=1, process_history=3, goal_displacement=3,
                  entry_yaw_error=1, entry_right_palm_z=1,
                  holding_valid_fraction=1, holding_gap=1)


def rotation6(matrix):
    return matrix[..., :, :2].flatten(-2)


def matrix6(value):
    columns = value.reshape(*value.shape[:-1], 3, 2)
    a = F.normalize(columns[..., 0], dim=-1, eps=1e-8)
    b = columns[..., 1] - (a * columns[..., 1]).sum(-1, keepdim=True) * a
    b = F.normalize(b, dim=-1, eps=1e-8)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


def rotation_exp(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    theta = vector.norm(dim=-1)[..., None, None]
    eye = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return eye + torch.sinc(theta / math.pi) * skew + .5 * torch.sinc(theta / (2 * math.pi)).square() * (skew @ skew)


def rotation_log(matrix):
    vector = .5 * torch.stack((matrix[:, 2, 1] - matrix[:, 1, 2],
                               matrix[:, 0, 2] - matrix[:, 2, 0],
                               matrix[:, 1, 0] - matrix[:, 0, 1]), -1)
    sine = vector.norm(dim=-1)
    cosine = ((matrix.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5).clamp(-1, 1)
    theta = torch.atan2(sine, cosine)
    scale = torch.where(sine > 1e-4, theta / sine.clamp_min(1e-8), 1 + sine.square() / 6)
    return vector * scale[:, None]


def straight_gate(margin, temperature=1.):
    """Exact hard forward gate, sigmoid input derivative in imagination."""
    soft = torch.sigmoid(margin / temperature)
    return (margin >= 0).float().detach() + (soft - soft.detach())


def frozen_frame(frame):
    return {key: value.detach() for key, value in frame.items()}


class Adapter:
    def __init__(self, active_ids, limits, scale):
        self.ids = torch.as_tensor(active_ids, device=limits.device, dtype=torch.long)
        self.followers = torch.tensor([i for i in range(46) if i not in active_ids], device=limits.device)
        self.limits, self.scale = limits, scale
        self.max_steps = limits.new_tensor(SECONDS) * 50
        self.dwell = limits.new_tensor(DWELL)
        self.contact_scale = limits.new_tensor([10., 10., 4., 4., 10., 10., 10., 10., 20., 20., 10., 10., 20., 20.])
        self.error_floor = limits.new_tensor([.01] * 92 + [.001] * 3 + [.01] * 3 + [.01] * 6 + [.1] * 14)

    def capture(self, env, state=None):
        b = env.base
        state = env.state() if state is None else state
        contacts = torch.cat([state[key].reshape(env.num_envs, width) for key, width in CONTACT_FIELDS], -1)
        physical = torch.cat((b.robot.data.joint_pos, b.robot.data.joint_vel, state['pos'],
                              rotation6(state['R']), b.box.data.root_lin_vel_w,
                              b.box.data.root_ang_vel_w, contacts), -1)
        aux = physical.new_zeros(env.num_envs, AUX_DIM)
        aux[:, 0] = b.age; aux[:, 1] = b.dwell
        aux[:, 2] = b.had_push; aux[:, 3] = b.had_receive; aux[:, 4] = env.opened
        if env.hold_window is not None:
            h = env.hold_window
            aux[:, 5] = h.elapsed; aux[:, 6] = h.gap
            aux[:, 7:] = torch.roll(h.history, -h.cursor, dims=1)
        reference = torch.cat((env.start_pos, env.goal_pos, env.start_yaw[:, None], env.initial_right_z[:, None]), -1)
        table = b.table.data.root_state_w[:, :7].clone()
        table[:, :3] -= b.scene.env_origins
        return frozen_frame(dict(s=physical, aux=aux, c=torch.cat((table, b.dr), -1),
                                 ref=reference, stage=env.stage.clone()))

    def policy_action(self, frame, proposal):
        return proposal

    def command(self, action, stage):
        raw = action * self.scale[stage]
        executed = raw.clamp(self.limits[:, 0], self.limits[:, 1])
        return executed, command_limit_cost((raw - executed).abs())

    def observation(self, frame, policy=None):
        s, aux, c, ref, stage = (frame[k] for k in ('s', 'aux', 'c', 'ref', 'stage'))
        pos, R = s[:, 92:95], matrix6(s[:, 95:101])
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        yaw_error = torch.atan2(torch.sin(yaw - ref[:, 6]), torch.cos(yaw - ref[:, 6]))
        # Process flags which cannot affect the current stage are exactly zero.
        flags = torch.stack((aux[:, 2] * (stage == 0), aux[:, 3] * (stage == 0), aux[:, 4] * (stage == 1)), -1)
        late = (stage >= 2).float()[:, None]
        extra = torch.cat((2 * (ref[:, 3:6] - pos) * late,
                           (yaw_error * (stage >= 2))[:, None],
                           (2 * ref[:, 7] * (stage == 1))[:, None],
                           ((aux[:, 7:].sum(-1) / 150) * (stage == 3))[:, None],
                           ((aux[:, 6] / 5) * (stage == 3))[:, None]), -1)
        obs = torch.cat((s[:, self.ids] / math.pi, s[:, 46 + self.ids] / 2,
                         2 * (pos - c[:, :3]), s[:, 95:107],
                         s[:, 107:STATE_DIM] / self.contact_scale,
                         (aux[:, 0] / self.max_steps[stage])[:, None],
                         (aux[:, 1] / self.dwell[stage])[:, None], flags, extra), -1)
        obs = obs.clamp(-10, 10)
        return obs if policy is None else obs[:, POLICY_INDICES[policy]]

    def critic_input(self, frame, policy):
        s = frame['s']
        return torch.cat((self.observation(frame, policy), s[:, self.followers] / math.pi,
                          s[:, 46 + self.followers] / 2, frame['c'][:, 7:]), -1)

    def task_input(self, frame):
        a = frame['aux']
        clock = torch.stack((a[:, 0] / self.max_steps[frame['stage']], a[:, 1] / self.dwell[frame['stage']]), -1)
        phase = torch.cat((clock, a[:, 2:5],
                           a[:, 5:7] / a.new_tensor([150., 5.]), a[:, 7:].mean(-1, keepdim=True)), -1)
        return torch.cat((frame['ref'], phase, F.one_hot(frame['stage'], 4).float()), -1)

    def inputs(self, frame, command):
        return torch.cat((frame['s'], frame['c'], command), -1)

    def targets(self, state, next_state):
        rotation = matrix6(next_state[:, 95:101]) @ matrix6(state[:, 95:101]).transpose(-1, -2)
        return torch.cat((next_state[:, :95] - state[:, :95], rotation_log(rotation),
                          next_state[:, 101:107] - state[:, 101:107], next_state[:, 107:]), -1)

    def integrate(self, state, delta):
        rotation = rotation_exp(delta[:, 95:98]) @ matrix6(state[:, 95:101])
        return torch.cat((state[:, :95] + delta[:, :95], rotation6(rotation),
                          state[:, 101:107] + delta[:, 98:104], delta[:, 104:].clamp_min(0)), -1)

    def advance_aux(self, frame, next_s, probabilities, open_latch=None, physical_gate=None):
        a, stage = frame['aux'], frame['stage']
        gate, failed, hard, soft, opened = probabilities.unbind(-1)
        g = straight_gate(gate - .5, .1) if physical_gate is None else physical_gate
        h, good = straight_gate(hard - .5, .1), straight_gate(soft - .5, .1)
        # Match native HoldWindow, including clearing the 150-sample history.
        valid_sample = h * good
        gap = (a[:, 6] + 1) * (1 - valid_sample)
        clear = (1 - h) + h * straight_gate(gap - 5.5, .5)
        history = torch.cat((a[:, 8:], valid_sample[:, None]), -1) * (1 - clear[:, None])
        elapsed = (a[:, 5] + 1).clamp_max(150) * (1 - clear)
        gap = gap * (1 - clear)
        hold = (stage == 3).float()
        history = history * hold[:, None]; elapsed = elapsed * hold; gap = gap * hold
        dwell = (a[:, 1] + 1) * g
        dwell = torch.where(stage == 3, elapsed, dwell)
        pushed = 1 - (1 - a[:, 2]) * (1 - straight_gate(next_s[:, 118] - .4, .2) * (stage == 0))
        received = 1 - (1 - a[:, 3]) * (1 - straight_gate(next_s[:, 108] - .5, .2) * (stage == 0))
        is_open = 1 - (1 - a[:, 4]) * (1 - straight_gate(opened - .5, .1) * (stage == 1))
        if open_latch is not None:
            is_open = open_latch
        aux = torch.cat(((a[:, 0] + 1)[:, None], dwell[:, None], pushed[:, None], received[:, None],
                         is_open[:, None], elapsed[:, None], gap[:, None], history), -1)
        success = straight_gate(dwell - self.dwell[stage] + .5, .5)
        held = straight_gate(elapsed - 149.5, .5) * straight_gate(history.sum(-1) - 142.5, .5) * valid_sample * (1 - clear)
        success = torch.where(stage == 3, held, success)
        timeout = ((a[:, 0] + 1) >= self.max_steps[stage]).float()
        done = 1 - (1 - success) * (1 - failed) * (1 - timeout)
        terminal_success = success.detach() + .02 * (success - success.detach())
        terminal = 40 * terminal_success - 3 * (failed + (1 - failed) * timeout * (1 - success))
        return aux, terminal, done
