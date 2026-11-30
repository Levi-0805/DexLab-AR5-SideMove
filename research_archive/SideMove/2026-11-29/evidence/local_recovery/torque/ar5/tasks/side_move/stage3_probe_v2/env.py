"""Independent Stage3 revision; archived Stage4 code and fixtures stay frozen."""
import json
import torch
from ar5 import ROOT
from ar5.control import absolute_targets
from ..stage1_probe.env import Stage1Env
from ..lift_probe.env import LiftEnv
from . import logic


class Stage3Env(LiftEnv):
    def __init__(self, stage=3, num_envs=256, device='cuda:0', seed=20261113, bank=None,
                 episode_seconds=8., dr=True, arm_noise_mm=12.):
        if stage != 3:
            raise ValueError('This recipe is exclusively Stage3')
        self.stage = 3
        self.fixtures = json.loads((ROOT/'configs/SideMoveStage3SeedsV2.json').read_text())['fixtures']
        self.start_pos = torch.zeros(num_envs, 3, device=device)
        self.goal_pos = torch.zeros_like(self.start_pos)
        self.start_yaw = torch.zeros(num_envs, device=device)
        self.dwell_steps = 25
        Stage1Env.__init__(self, num_envs, device, seed, bank, episode_seconds, dr, 'v7', arm_noise_mm)

    def calibrate_actions(self):
        self.ready = torch.tensor(self.fixtures[0]['target'], device=self.device)
        scale, std, levers = Stage1Env.calibrate_actions(self)
        for i in (0, 13):
            hand = std.new_tensor([.015, .040, .035, .035, .035, .035])
            std[i+7:i+13] = hand/scale[i+7:i+13]
        return scale, std.clamp_min(1e-4), levers

    def set_reference(self, ids=None):
        super().set_reference(ids)
        ids = torch.arange(self.num_envs, device=self.device) if ids is None else ids
        self.goal_pos[ids, 2] = self.start_pos[ids, 2]+.100

    def state(self):
        s = super().state()
        error, reach, gap, cosine, angle = logic.geometry(s['pos'], s['R'], s['palms'], s['palm_R'])
        q = self.robot.data.joint_pos[:, self.ids]
        margin = torch.minimum(q-self.limits[:, 0], self.limits[:, 1]-q)
        wrists = torch.stack((margin[:, 4:7].amin(-1), margin[:, 17:20].amin(-1)), -1)
        s.update(reach_vector=error, reach=reach, palm_gap=gap, palm_normal_cosine=cosine,
                 hand_orientation_error=angle, wrist_margin=wrists,
                 height_gain=s['pos'][:, 2]-self.start_pos[:, 2],
                 fore_aft=s['pos'][:, 0]-self.start_pos[:, 0], lateral=s['pos'][:, 1]-self.start_pos[:, 1])
        return s

    def observation(self, state=None):
        s = self.state() if state is None else state
        base = super().observation(s)
        extra = torch.cat((s['palm_normal_cosine'], s['wrist_margin']/.15,
                           (s['height_gain']/.10)[:, None], (s['fore_aft']/.05)[:, None]), -1)
        return torch.cat((base[:, :-4], extra, base[:, -4:]), -1).clamp(-10, 10)

    def step(self, actions, auto_reset=True):
        self.targets = absolute_targets(actions, self.scale, self.limits)
        self.actions = actions.clone()
        self.physics()
        self.age += 1
        s = self.state()
        s['command_limit_excess'] = (actions*self.scale-self.targets).abs()
        gate = logic.success_gate(s)
        self.dwell = torch.where(gate, self.dwell+1, 0)
        success = self.dwell >= self.dwell_steps
        finite = torch.isfinite(self.robot.data.joint_pos).all(-1)
        failed = logic.failure(s, finite)
        timeout = self.age >= self.max_steps
        done = success | failed | timeout
        reward, terms = logic.reward(s, self.robot.data.joint_vel[:, self.ids], success, failed | (timeout & ~success))
        self.progress = terms['progress']
        self.episode_return += reward
        self.episode_max_progress = torch.maximum(self.episode_max_progress, self.progress)
        self.last_state, self.last_terms = s, terms
        info = dict(success=success.clone(), failed=failed.clone(), timeout=timeout.clone(), state=s,
                    terms=terms, terminal_observation=self.observation(s))
        ended = done.nonzero().flatten()
        for i in ended.tolist():
            self.completed.append(dict(success=bool(success[i]), failed=bool(failed[i]), timeout=bool(timeout[i]),
                length=int(self.age[i]), reward=float(self.episode_return[i]), max_progress=float(self.episode_max_progress[i]),
                clearance=float(s['clearance'][i]), dwell_steps=int(self.dwell[i]),
                palm_N=s['palm_load'][i].tolist(), bottom_N=s['bottom_load'][i].tolist()))
        if len(ended) and auto_reset:
            self.reset(ids=ended)
            return self.observation(), reward, done, info
        return info['terminal_observation'], reward, done, info
