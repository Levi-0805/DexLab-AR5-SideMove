"""Prepared-grasp residual PPO curriculum; not an end-to-end SideMove score.

Four long-finger commands per hand are confined to two axes. Native PD,
contact dynamics and arm-only gravity compensation are unchanged.
"""
import copy
import torch
from torch import nn
from .hand_synergy import coordinated_basis, decode, finger_support, support_quality
from .joint.ppo import PrivatePolicy, IndependentBundle
from .joint.holding import HoldWindow
from .joint.state import unpack, capture


class ResidualBundle(IndependentBundle):
    def __init__(self, obs_dim, device):
        nn.Module.__init__(self)
        self.policies = nn.ModuleList()
        for _ in range(4):
            p = PrivatePolicy(obs_dim, torch.zeros(26), torch.full((26,), .15))
            p.actor[-1] = nn.Linear(128, 22)
            nn.init.zeros_(p.actor[-1].weight); nn.init.zeros_(p.actor[-1].bias)
            p.log_std = nn.Parameter(torch.full((22,), .15).log())
            p.initial_std = torch.full((22,), .15)
            self.policies.append(p)
        self.to(device)

    @torch.no_grad()
    def act(self, obs, factor, deterministic=False):
        stage = obs[:, -4:].argmax(-1)
        action = obs.new_empty(len(obs), 22); lp = obs.new_empty(len(obs))
        value = lp.clone(); mean = action.clone(); sigma = action.clone()
        for k, p in enumerate(self.policies):
            ids = stage == k
            if not ids.any(): continue
            d = p.distribution(obs[ids], factor[ids])
            a = d.mean if deterministic else d.sample()
            action[ids] = a; lp[ids] = d.log_prob(a).sum(-1)
            value[ids] = p.value(obs[ids]); mean[ids] = d.mean; sigma[ids] = d.stddev
        return action, lp, value, mean, sigma


def finger_reward(loads, weight):
    f = loads / weight[:, None, None].clamp_min(.1)
    q = support_quality(loads, weight)
    weakest = (f / .025).clamp(0, 1).amin(-1)
    return (.10 * weakest + .025 * (q['effective_fingers']/4).clamp(0, 1)
            - .10 * (q['dominant_share']-.55).clamp_min(0)).mean(-1)


class PreparedGraspEnv:
    """Slow 6 cm lift, then 3 s bilateral four-finger hold from measured seeds.

    IK supplies a slow reference, PPO learns bounded residuals. Seeds are
    already grasped and airborne: this is explicitly NOT grasp acquisition.
    """
    observation_dim = 192

    def __init__(self, native, seeds):
        self.native = native; self.base = b = native.base
        self.num_envs = n = native.num_envs; self.device = d = native.device
        self.stage = native.stage
        self.seeds = seeds
        names = [b.robot.joint_names[i] for i in b.ids]
        self.fingers = torch.tensor([[names.index(f'{s}_hand_Joint{i}') for i in range(2,6)] for s in 'LR'], device=d)
        self.direct = torch.tensor([i for i in range(26) if i not in self.fingers.flatten().tolist()], device=d)
        self.basis = coordinated_basis(device=d)
        self.seed_id = torch.zeros(n, dtype=torch.long, device=d)
        self.start_z = torch.zeros(n, device=d)
        self.origin = torch.zeros(n, 3, device=d)
        self.streak = torch.zeros(n, dtype=torch.long, device=d)
        self.window = HoldWindow(n,d)
        self.hold_reference = torch.zeros(n,26,device=d)
        self.prev_delta = torch.zeros(n,26,device=d)
        self.attempted_writes = 0
        self.completed = []
        # Path is computed once per measured seed, using actual native FK.
        fields = unpack(seeds['states'].to(d))
        paths = fields['target'][None].repeat(21,1,1)
        self.path_error = 0.
        for hand in range(2):
            kin = copy.copy(b.arms[hand])
            kin.lower = b.servo.low[hand*7:hand*7+7]+.01
            kin.upper = b.servo.high[hand*7:hand*7+7]-.01
            aid = b.arm_ids[hand*7:hand*7+7]; col = b.arm_columns[hand*7:hand*7+7]
            q = fields['q'][:, aid]
            T,_ = kin.fk_jac(q)
            bias = fields['target'][:, col]-q
            for j in range(1,21):
                q, error = kin.solve(q, T[:,:3,3]+q.new_tensor([0,0,.06])*j/20, T[:,:3,:3], iterations=30)
                self.path_error = max(self.path_error,float(error.max()))
                paths[j,:,col] = q+bias
        if self.path_error > .003: raise ValueError(f'Unreachable slow reference: {self.path_error}')
        if not torch.isfinite(paths).all(): raise ValueError('Nonfinite reference')
        self.paths = paths
        self.reset()

    @torch.no_grad()
    def reset(self, seed=None, ids=None, fixed_stage=None):
        if seed is not None: torch.manual_seed(seed)
        ids = torch.arange(self.num_envs,device=self.device) if ids is None else ids
        which = torch.randint(len(self.seeds['states']),(len(ids),),device=self.device)
        self.seed_id[ids] = which
        # Half hold starts keep the holding policy supplied before lift learns.
        stages = torch.where(torch.rand(len(ids),device=self.device)<.5,2,3) if fixed_stage is None else torch.full_like(ids,fixed_stage)
        self.native.restore(self.seeds['states'][which.cpu()],ids,stages)
        self.base.servo.restore(ids,self.seeds['servo'][which.cpu()].to(self.device))
        s = self.native.state()
        self.start_z[ids] = s['pos'][ids,2]; self.origin[ids] = s['pos'][ids]
        self.native.goal_pos[ids,2] = self.start_z[ids]+torch.where(stages==2,.06,0.)
        self.hold_reference[ids] = self.base.targets[ids]
        self.window.reset(ids); self.streak[ids] = 0; self.prev_delta[ids] = 0
        return self.observation()

    def reference(self):
        # 0.5 s settle + 3 s lift with smooth start and stop.
        t = ((self.base.age.float()*.02-.5)/3).clamp(0,1)
        u = (t.square()*(3-2*t))*20
        j = u.long().clamp_max(19); frac = (u-j)[:,None]
        ref = self.paths[j,self.seed_id]*(1-frac)+self.paths[j+1,self.seed_id]*frac
        return torch.where((self.stage==3)[:,None],self.hold_reference,ref)

    def observation(self, state=None):
        obs = self.native.observation(state)
        return torch.cat((obs[:,:-4],self.reference(),(self.base.age.float()*.02/8).clamp(0,1)[:,None],obs[:,-4:]),-1)

    def noise_factor(self):
        return torch.ones(self.num_envs,device=self.device)

    @torch.no_grad()
    def step(self, action, with_noise_factor=False, *, autoreset=True):
        from .joint.bootstrap import guards, unguard
        from .stage1_probe.scene import contact_points
        b = self.base; old_stage = self.stage.clone()
        ref = self.reference(); target = ref.clone()
        residual = action.tanh()
        target[:,self.direct] += .06*residual[:,:18]
        for hand in range(2):
            c = self.fingers[hand]
            target[:,c] = decode(.08*residual[:,18+2*hand:20+2*hand],ref[:,c],self.basis,b.limits[c,0],b.limits[c,1])
        # A common per-hand contraction preserves the two-dimensional plane.
        delta = (target-b.targets).clamp(-.012,.012)  # 0.6 rad/s arm/thumb
        for hand in range(2):
            c = self.fingers[hand]; change = target[:,c]-b.targets[:,c]
            contraction = (.008/change.abs().amax(-1).clamp_min(1e-9)).clamp_max(1)
            delta[:,c] = change*contraction[:,None]  # 0.4 rad/s fingers
        b.targets.copy_((b.targets+delta).clamp(b.limits[:,0],b.limits[:,1]))
        original, attempted = guards(self.native)
        try: b.physics()
        finally: unguard(self.native,original)
        self.attempted_writes += len(attempted)
        b.age += 1
        s = self.native.state()
        points,force = contact_points(b.scene['box_contact'],self.num_envs,b.physics_dt)
        loads = finger_support(points,force,b.box.data.root_pos_w,s['R'])
        quality = support_quality(loads,s['weight'])
        finite = torch.isfinite(b.robot.data.joint_pos).all(-1)&torch.isfinite(s['pos']).all(-1)
        safe = finite&(s['clearance']>.035)&(s['platform_load']<.05*s['weight'])
        safe &= (s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)&(s['tilt']<.35)
        # Both hands must load all four fingers; no single-finger shortcut.
        four = quality['qualified'].all(-1)
        stable = four&safe&(s['speed']<.08)&(s['spin']<.7)
        gain = s['pos'][:,2]-self.start_z
        self.streak = torch.where(stable,self.streak+1,0)
        lift = (old_stage==2)&(gain>.045)&(self.streak>=25)&(b.age>=175)
        held = self.window.update(safe,stable&(s['speed']<.04),old_stage==3)
        success = lift|held
        failed = ~finite|(s['clearance']<.005)|(s['tilt']>.55)|(s['speed']>.6)
        failed |= (s['pos']-self.origin).norm(dim=-1)>.20
        success &= ~failed
        timeout = b.age>=400
        desired_gain = torch.where(old_stage==2,torch.full_like(gain,.06),torch.zeros_like(gain))
        pose = torch.exp(-((gain-desired_gain)/.04).square()-((s['pos'][:,:2]-self.origin[:,:2]).norm(dim=-1)/.04).square())
        reward = finger_reward(loads,s['weight'])*safe + .04*pose*stable
        reward -= .10*(s['speed']-.04).clamp_min(0)+.02*s['spin'].clamp_max(5)
        reward -= .003*residual.square().mean(-1)+.01*((delta-self.prev_delta)/.012).square().mean(-1)
        reward += 8*success.float()-5*failed.float()-.005
        self.prev_delta.copy_(delta)
        if not torch.isfinite(reward).all(): raise RuntimeError('Nonfinite four-finger reward')
        boundary = success|failed|timeout
        for k in (2,3):
            selected = old_stage==k
            done = selected&boundary
            self.completed.extend([dict(stage=k,success=bool(success[i]),seed=int(self.seed_id[i])) for i in done.nonzero().flatten().tolist()])
        lifted = (success&(old_stage==2)).nonzero().flatten()
        if len(lifted):
            before = capture(b,lifted); servo = b.servo.capture(lifted).clone()
            self.native.enter(lifted,torch.full_like(lifted,3))
            assert torch.equal(before,capture(b,lifted)), 'Handoff changed physics'
            assert torch.equal(servo,b.servo.capture(lifted)), 'Handoff changed servo'
            self.hold_reference[lifted] = b.targets[lifted]
            self.origin[lifted] = s['pos'][lifted]; self.start_z[lifted] = s['pos'][lifted,2]
            self.window.reset(lifted); self.streak[lifted] = 0
        info = dict(terms={},stage=old_stage,success=success,failed=failed,timeout=timeout,
                    next_noise_factor=self.noise_factor(),four=four,count=quality['count'],speed=s['speed'],gain=gain)
        if autoreset:
            ids = (failed|timeout|(success&(old_stage==3))).nonzero().flatten()
            if len(ids): self.reset(ids=ids)
        return self.observation(),reward,boundary,info
