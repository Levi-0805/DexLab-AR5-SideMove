"""Exact terminal-state resets; there is no geometric seed generator or reset IK."""
import torch
from ..stage1_probe.env import Stage1Env
from ..lift_probe.env import LiftEnv
from ..stage3_probe_v2.env import Stage3Env as PreviousStage3
from .bank import validate_payload, STATE_KEYS
from . import logic


class Stage3Env(PreviousStage3):
    def __init__(self, stage=3, num_envs=256, device='cuda:0', seed=20261114, bank=None,
                 episode_seconds=8., dr=True, arm_noise_mm=20.):
        if stage != 3 or bank is None:
            raise ValueError('A measured Stage2 terminal bank is mandatory')
        validate_payload(bank)
        self.endpoint_payload = bank
        self.endpoint_states = {k:bank['states'][k] for k in STATE_KEYS}
        self.ready_endpoint = self.endpoint_states['target'][0].clone()
        self.stage = 3
        self.start_pos = torch.zeros(num_envs, 3, device=device)
        self.goal_pos = torch.zeros_like(self.start_pos)
        self.start_yaw = torch.zeros(num_envs, device=device)
        self.dwell_steps = 25
        Stage1Env.__init__(self, num_envs, device, seed, self.endpoint_states,
                           episode_seconds, True, 'v7', arm_noise_mm)
        if self.robot.joint_names != bank['joint_names']:
            raise ValueError('Endpoint joint order differs from the robot asset')

    def calibrate_actions(self):
        self.ready = self.ready_endpoint.to(self.device)
        scale, std, levers = Stage1Env.calibrate_actions(self)
        for i in (0, 13):
            std[i+7:i+13] = std.new_tensor([.012, .100, .050, .050, .050, .050])/scale[i+7:i+13]
        self.thumb_tip_ids = [[self.robot.find_bodies(f'{side}_B06_{part}')[0][0]
                               for part in ('Link13', 'Link14')] for side in ('L', 'R')]
        return scale, std.clamp_min(1e-4), levers

    def make_seeds(self, *args, **kwargs):
        raise RuntimeError('Synthetic Stage3 seeds and reset IK are prohibited')

    def nominal_states(self, *args, **kwargs):
        raise RuntimeError('Stage3 must sample measured terminal states')

    def reset_from_indices(self, index):
        """Evaluation covers specified measured endpoints without replacement."""
        index = index.detach().cpu().long()
        if index.shape != (self.num_envs,) or index.min() < 0 or index.max() >= len(self.bank['q']):
            raise ValueError('Invalid exact endpoint indices')
        ids = torch.arange(self.num_envs, device=self.device)
        self.bank_index[:] = index.to(self.device)
        self.restore({k:v[index] for k,v in self.bank.items()}, ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(self.physics_dt)
        self.last_state = None
        self.set_reference()
        return self.observation()

    def state(self):
        s = super().state()
        tips = self.robot.data.body_pos_w[:, self.thumb_tip_ids]-self.scene.env_origins[:, None, None]
        s['thumb_clearance'] = logic.thumb_clearance(s['pos'], s['R'], s['palms'], s['palm_R'], tips)
        return s

    def observation(self, state=None):
        s = self.state() if state is None else state
        base = super().observation(s)
        return torch.cat((base[:, :-4], s['thumb_clearance']/.05, base[:, -4:]), -1).clamp(-10, 10)

    def step(self, actions, auto_reset=True):
        # PreviousStage3's integration and absolute motor mapping are reused;
        # reward/success below are resolved by this module's fixed logic.
        from ar5.control import absolute_targets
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
