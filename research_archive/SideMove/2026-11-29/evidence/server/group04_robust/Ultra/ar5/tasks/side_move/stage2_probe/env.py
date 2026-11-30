"""Stage2 physics reuses the validated Stage1 scene and absolute motor control."""
import json
import torch
from ar5 import ROOT
from ar5.control import absolute_targets
from ..stage1_probe.env import Stage1Env
from ..stage1_probe.scene import contact_points, JOINTS
from ..stage1_probe.logic import failure
from . import logic


class Stage2Env(Stage1Env):
    def __init__(self, num_envs=256, device='cuda:0', seed=20261110, bank=None,
                 episode_seconds=8., dr=True, arm_noise_mm=15.):
        self.fixtures = json.loads((ROOT/'configs/SideMoveStage2Seeds.json').read_text())['fixtures']
        self.opened = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.initial_right_z = torch.zeros(num_envs, device=device)
        super().__init__(num_envs, device, seed, bank, episode_seconds, dr, 'v7', arm_noise_mm)

    def calibrate_actions(self):
        self.ready = torch.tensor(self.fixtures[0]['target'], device=self.device)
        self.fixture_delta = self.ready.new_tensor([0., -.020, 0.])
        self.fixture_joint_delta = torch.zeros_like(self.ready)
        for i,kin in enumerate(self.arms):
            sl = slice(i*13,i*13+7)
            T,_ = kin.fk_jac(self.ready[sl][None])
            solved,error = kin.solve(self.ready[sl][None], T[:,:3,3]+self.fixture_delta, T[:,:3,:3], iterations=16)
            if error.max() > .001:
                raise RuntimeError('Stage2 over-edge fixture is unreachable')
            self.fixture_joint_delta[sl] = solved[0]-self.ready[sl]
            self.ready[sl] = solved[0]
        return super().calibrate_actions()

    def nominal_states(self, n):
        f = self.fixtures[0]
        q = torch.tensor(f['q']).repeat(n, 1)
        ordered = [f['joint_names'].index(name) for name in self.robot.joint_names]
        q = q[:, ordered]
        q[:,self.ids] += self.fixture_joint_delta.cpu()
        box = torch.tensor(f['box']).repeat(n,1)
        box[:,:3] += self.fixture_delta.cpu()
        return dict(q=q, qd=torch.zeros_like(q), target=self.ready.repeat(n, 1).cpu(),
                    box=box, table=torch.tensor(f['table']).repeat(n, 1),
                    dr=torch.tensor(f['dr']).repeat(n, 1))

    def make_seeds(self, size=8192, seed=None):
        s = {k:v.to(self.device) for k,v in self.nominal_states(size).items()}
        if not self.dr_enabled:
            return {k:v.cpu() for k,v in s.items()}
        g = torch.Generator(device=self.device).manual_seed(self.seed if seed is None else seed)
        def rnd(*shape): return torch.rand(*shape, device=self.device, generator=g)
        offset = (rnd(size, 3)-.5)*s['box'].new_tensor([.008, .008, .002])
        s['box'][:, :3] += offset; s['table'][:, :3] += offset
        # Translate the whole contact geometry, then solve at the new arm pose.
        for i,kin in enumerate(self.arms):
            sl = slice(13*i, 13*i+7)
            T,_ = kin.fk_jac(s['target'][:, sl])
            solved,error = kin.solve(s['target'][:, sl], T[:, :3, 3]+offset, T[:, :3, :3], iterations=12)
            if error.max() > .001:
                raise RuntimeError('Stage2 seed IK residual exceeds 1 mm')
            delta = solved-s['target'][:, sl]
            s['q'][:, [self.ids[j] for j in range(13*i, 13*i+7)]] += delta
            s['target'][:, sl] = solved
            hand = slice(13*i+7, 13*i+13)
            jitter = (rnd(size, 6)-.5)*.008
            s['target'][:, hand] += jitter
            s['q'][:, [self.ids[j] for j in range(13*i+7, 13*i+13)]] += jitter
        for m in JOINTS['mimic_joints']:
            j = self.robot.joint_names.index(m['name']); parent = self.robot.joint_names.index(m['parent'])
            s['q'][:, j] = s['q'][:, parent]*m['mult']+m['offset']
        s['dr'] = torch.stack((.90+.20*rnd(size), .30+.10*rnd(size), .95+.10*rnd(size),
                               .95+.10*rnd(size), .32+.06*rnd(size), .27+.06*rnd(size)), -1)
        return {k:v.cpu() for k,v in s.items()}

    def set_reference(self, ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if ids is None else ids
        self.initial_right_z[ids] = (self.robot.data.body_pos_w[:, self.palm_ids[1], 2]-self.scene.env_origins[:, 2])[ids]
        self.opened[ids] = False

    def reset(self, seed=None, ids=None):
        super().reset(seed, ids)
        self.set_reference(ids)
        return self.observation()

    def state(self):
        s = super().state()
        desired,error,reach,angle = logic.geometry(s['pos'], s['R'], s['palms'], s['palm_R'], s['left_gap'])
        s.update(desired_palms=desired, reach_vector=error, reach=reach, hand_orientation_error=angle,
                 right_down=self.initial_right_z-s['palms'][:, 1, 2])
        p,f = contact_points(self.scene['box_contact'], self.num_envs, self.physics_dt)
        local = torch.einsum('nfwi,nij->nfwj', p-self.box.data.root_pos_w[:, None, None], s['R'])
        fl = torch.einsum('nfwi,nij->nfwj', f, s['R'])
        mask = ((local[..., 2]+.0625).abs() < .014) & (local[..., 0].abs() < .185) & (local[..., 1].abs() < .333)
        mask &= fl[..., 2] > .25*f.norm(dim=-1)
        up = torch.where(mask, f[..., 2].clamp_min(0.), 0.)
        support_y = []
        for i in (0,1):
            sl = slice(i*17+5, i*17+17)
            load = up[:, sl].sum((1,2))
            mean_y = (up[:, sl]*local[:, sl, :, 1]).sum((1,2))/load.clamp_min(.001)
            depth = .32-(1 if i == 0 else -1)*mean_y
            support_y.append(torch.where(load > .05, depth, 0.))
        s['insertion_depth'] = torch.stack(support_y, -1)
        s['left_up_force'] = f[:, :17, :, 2].clamp_min(0.).sum((1,2))
        # Keep a physically meaningful 6D endpoint in the inherited observation.
        goal = s['stage1_goal'].clone()
        goal[:,1] = s['edge']-.075
        goal[:, 2] = s['height']+.0625*torch.cos(s['roll'])-s['com_edge']*torch.sin(s['roll'])
        s['stage1_goal'] = goal
        return s

    def observation(self, state=None):
        s = self.state() if state is None else state
        base = super().observation(s)[:, :-3]
        extra = torch.stack((s['left_gap']/.05, s['right_down']/.05, s['roll']/.2,
                             s['insertion_depth'][:,0]/.05, s['insertion_depth'][:,1]/.05,
                             self.opened.float()), -1)
        onehot = base.new_tensor([0.,1.,0.]).expand(self.num_envs, 3)
        return torch.cat((base, extra, onehot), -1).clamp(-10,10)

    def step(self, actions, auto_reset=True):
        self.targets = absolute_targets(actions, self.scale, self.limits)
        self.actions = actions.clone(); self.physics(); self.age += 1
        s = self.state(); s['command_limit_excess'] = (actions*self.scale-self.targets).abs()
        self.opened |= logic.natural_open(s)
        s['natural_open_history'] = self.opened.clone()
        gate = logic.success_gate(s, self.opened)
        self.dwell = torch.where(gate, self.dwell+1, 0)
        success = self.dwell >= logic.DWELL
        failed = failure(s, torch.isfinite(self.robot.data.joint_pos).all(-1))
        timeout = self.age >= self.max_steps
        done = success | failed | timeout
        reward,terms = logic.reward(s, self.robot.data.joint_vel[:,self.ids], success, failed | (timeout & ~success))
        self.progress = terms['progress']; self.episode_return += reward
        self.episode_max_progress = torch.maximum(self.episode_max_progress, self.progress)
        self.last_state,self.last_terms = s,terms
        info = dict(success=success.clone(), failed=failed.clone(), timeout=timeout.clone(),
                    state=s, terms=terms, terminal_observation=self.observation(s))
        ended = done.nonzero().flatten()
        for i in ended.tolist():
            self.completed.append(dict(success=bool(success[i]), failed=bool(failed[i]), timeout=bool(timeout[i]),
                length=int(self.age[i]), reward=float(self.episode_return[i]), max_progress=float(self.episode_max_progress[i]),
                opened=bool(self.opened[i]), left_load=float(s['bottom_load'][i,0]), right_load=float(s['bottom_load'][i,1])))
        if len(ended) and auto_reset:
            self.reset(ids=ended)
            return self.observation(),reward,done,info
        return info['terminal_observation'],reward,done,info
