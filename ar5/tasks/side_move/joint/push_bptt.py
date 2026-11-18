"""Short model rollouts for the Push actor, with a native on-policy acceptance test."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..stage1_probe.logic import continuous_reward_v7
from .supermimic.adapter import matrix6


# Columns of JointEnv.observation. Commands, goal, table, start pose, clock,
# contact latches and the stage label have known updates in the Push task.
DYNAMIC = (*range(52), *range(78, 117), *range(123, 137), 138, *range(141, 146), *range(150, 161))


def windows(batch, worlds, horizon):
    """Flat time-major starts with real successors in the same Push episode."""
    live = (batch['obs'][:, -4] == 1) & ~batch['boundary']
    time_major = live.reshape(-1, worlds)
    if len(time_major) <= horizon:
        return live.new_empty(0, dtype=torch.long)
    valid = time_major[:-1].unfold(0, horizon, 1).all(-1)
    return valid.flatten().nonzero().flatten()


def analytic_reward(post, speed, weight, excess):
    """Decode the native R7 nonterminal reward from the predicted next observation."""
    position = .5 * post[:, 78:81]
    table = .5 * post[:, 117:120]
    rotation = matrix6(post[:, 81:87])
    tilt = torch.atan2(rotation[:, :2, 2].norm(dim=-1), rotation[:, 2, 2])
    x_error = position[:, 0] - (table[:, 0] - .1525)
    state = dict(pos=position, stage1_start_y=table[:, 1], stage1_span=.345,
                 stage1_x_error=x_error, x_error=x_error, center_height_error=position[:, 2]-(table[:, 2]+.1625),
                 tilt=tilt, yaw=torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0]),
                 com_edge=table[:, 1]-.32-position[:, 1], speed=post[:, 87:90].norm(dim=-1),
                 spin=post[:, 90:93].norm(dim=-1), left_push=10*post[:, 134].clamp_min(0),
                 bottom_load=10*post[:, 123:125].clamp_min(0), weight=weight,
                 hand_table_force=20*post[:, 131:133].clamp_min(0), arm_table_force=20*post[:, 135].clamp_min(0),
                 body_force=20*post[:, 136].clamp_min(0), contact_speed=speed.clamp_min(0),
                 command_limit_excess=excess)
    return continuous_reward_v7(state, 2*post[:, 26:52])[0]


class PushDynamics(nn.Module):
    def __init__(self, scale, std, limits, width):
        super().__init__()
        self.register_buffer('scale', scale.detach().clone())
        self.register_buffer('noise_rad', (scale * std).detach().clamp_min(.01))
        self.register_buffer('limits', limits.detach().clone())
        self.register_buffer('dynamic', torch.tensor(DYNAMIC, dtype=torch.long))
        outputs = len(DYNAMIC) + 2  # native motion/contact deltas and two absolute contact-point speeds
        self.register_buffer('offset', torch.zeros(outputs))
        self.register_buffer('unit', torch.ones(outputs))
        self.net = nn.Sequential(nn.Linear(165+26+1, width), nn.SiLU(), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, outputs))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def command(self, action):
        raw = self.scale * action
        applied = raw.clamp(self.limits[:, 0], self.limits[:, 1])
        return applied, (raw - applied).abs()

    @torch.no_grad()
    def calibrate(self, obs, post, speed):
        targets = torch.cat((post[:, self.dynamic] - obs[:, self.dynamic], speed), dim=1)
        self.offset.copy_(targets.mean(0))
        self.unit.copy_(targets.std(0, unbiased=False).clamp_min(.002))

    def forward(self, obs, action, weight, normalize):
        applied, excess = self.command(action)
        servo_error = ((applied - math.pi*obs[:, :26]) / self.noise_rad).clamp(-16, 16)
        features = torch.cat((normalize(obs), servo_error, weight[:, None]/10.), dim=1)
        prediction = self.offset + self.unit*self.net(features)
        delta, speed = prediction[:, :-2], prediction[:, -2:]
        post = obs.index_copy(1, self.dynamic, obs[:, self.dynamic] + delta)
        post[:, 52:78] = applied / math.pi
        post[:, 120:123] = obs[:, 120:123] + obs[:, 78:81] - post[:, 78:81]
        post[:, 137] = obs[:, 137] + 1/600
        post[:, 139] = torch.maximum(obs[:, 139], (post[:, 134] > .04).to(obs.dtype))
        post[:, 140] = torch.maximum(obs[:, 140], (post[:, 124] > .05).to(obs.dtype))
        return post.clamp(-10, 10), speed, excess

    def error(self, prediction, truth, speed, native_speed):
        residual = torch.cat((prediction[:, self.dynamic]-truth[:, self.dynamic], speed-native_speed), dim=1)
        return F.smooth_l1_loss(residual/self.unit, torch.zeros_like(residual))


def lower_bound(difference, world, count):
    """Equal-weight world means and a one-sided conservative 1.96-SE screen."""
    sums = difference.new_zeros(count).scatter_add_(0, world, difference)
    rows = torch.bincount(world, minlength=count)
    means = sums[rows > 0] / rows[rows > 0]
    if len(means) < 8:
        return None
    return float(means.mean() - 1.96*means.std()/math.sqrt(len(means)))


def direction_supported(mode, lower_ppo, lower_random, upper_ppo):
    if lower_ppo is None or lower_random is None or upper_ppo is None:
        return False
    if mode == 'superiority':
        return min(lower_ppo, lower_random) > 0
    if mode == 'bounded_trial':
        # The paired native skill/chain evaluations are the efficacy test.
        # Veto a direction with clear native surrogate harm even at this small KL.
        return upper_ppo >= 0
    raise ValueError(f'Unknown BPTT acceptance mode {mode}')


class PushBPTT:
    def __init__(self, policy, env, cfg, seed):
        self.cfg, self.policy = cfg, policy
        self.worlds, self.device = env.num_envs, policy.log_std.device
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed+71)
            self.model = PushDynamics(env.scale[0], env.initial_std[0], env.base.limits, cfg['width']).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg['model_lr'], weight_decay=1e-5)
        self.rng = torch.Generator(device=self.device).manual_seed(seed+73)
        self.updates = self.trials = self.accepted = 0

    def sample(self, pool, count):
        return pool[torch.randint(len(pool), (count,), generator=self.rng, device=self.device)]

    def rollout_fit(self, batch, starts, horizon, audit=False):
        model, n = self.model, self.worlds
        first = batch['obs'][starts]
        obs = first
        loss = first.new_zeros(())
        persistence = loss.clone()
        reconstruction = loss.clone()
        weight = batch['push_context'][starts, 0]
        first_speed = batch['push_context'][starts, 1:]
        for step in range(horizon):
            ix = starts + step*n
            truth = batch['obs'][ix+n]
            native_speed = batch['push_context'][ix, 1:]
            obs, speed, excess = model(obs, batch['action'][ix], weight, self.policy.norm)
            loss = loss + model.error(obs, truth, speed, native_speed)
            if audit:
                persistence = persistence + model.error(first, truth, first_speed, native_speed)
                actual = analytic_reward(truth, native_speed, weight, excess)
                reconstruction = reconstruction + (actual-batch['raw_reward'][ix]).abs().mean()
        return loss/horizon, persistence/horizon, reconstruction/horizon

    def imagined_return(self, obs, weight):
        total = obs.new_zeros(len(obs))
        for step in range(self.cfg['horizon']):
            action = self.policy.actor(self.policy.norm(obs))
            obs, speed, excess = self.model(obs, action, weight, self.policy.norm)
            total = total + self.cfg['gamma']**step * analytic_reward(obs, speed, weight, excess)
        return total.mean()

    def update(self, batch, iteration, ppo_cfg):
        cfg = self.cfg
        starts = windows(batch, self.worlds, cfg['horizon'])
        held = starts.remainder(self.worlds).remainder(5) == 0
        train, valid = starts[~held], starts[held]
        report = dict(train_windows=len(train), validation_windows=len(valid), applied=False)
        if not len(train) or not len(valid):
            return dict(report, reason='insufficient_windows')
        if not self.updates:
            ix = self.sample(train, 4096)
            self.model.calibrate(batch['obs'][ix], batch['obs'][ix+self.worlds], batch['push_context'][ix, 1:])
        for _ in range(cfg['fit_steps']):
            ix = self.sample(train, cfg['batch_size'])
            loss = self.rollout_fit(batch, ix, cfg['fit_horizon'])[0]
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            self.opt.step()
            self.updates += 1
        with torch.no_grad():
            err, constant, reconstruction = self.rollout_fit(batch, self.sample(valid, 512), cfg['horizon'], audit=True)
        report.update(model_steps=self.updates, model_error=float(err), persistence_error=float(constant),
                      native_reward_mae=float(reconstruction), trials=self.trials, accepted=self.accepted)
        if iteration % cfg['trial_every'] or self.updates < cfg['warmup_steps']:
            return dict(report, reason='fitting')
        if not (err < constant and reconstruction < cfg['reward_mae_max']):
            return dict(report, reason='validation')
        return self.propose(batch, train, ppo_cfg, report)

    def propose(self, batch, train, ppo_cfg, report):
        cfg, policy, n = self.cfg, self.policy, self.worlds
        params = list(policy.actor.parameters())
        ix = self.sample(train, cfg['batch_size'])
        self.model.requires_grad_(False)
        try:
            objective = self.imagined_return(batch['obs'][ix], batch['push_context'][ix, 0])
            grads = torch.autograd.grad(objective, params)
        finally:
            self.model.requires_grad_(True)
        norm = torch.stack([g.norm() for g in grads]).norm()
        if not torch.isfinite(norm) or norm < 1e-10:
            return dict(report, reason='invalid_gradient')
        direction = [g/norm for g in grads]
        # Reserve whole native worlds for the directional test. Include terminal
        # transitions because their GAE is essential to genuine task completion.
        worlds = torch.arange(0, n, 5, device=self.device)
        worlds = worlds[torch.randperm(len(worlds), device=self.device, generator=self.rng)[:cfg['gate_worlds']]]
        ids = torch.arange(len(batch['obs']), device=self.device).reshape(-1, n)[:, worlds].flatten()
        ids = ids[batch['obs'][ids, -4] == 1]
        if len(ids) < 64:
            return dict(report, reason='insufficient_gate')
        self.trials += 1
        obs, actions, factor = (batch[k][ids] for k in ('obs','action','factor'))
        advantage = batch['advantage'][ids]
        advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-5)
        cal = self.sample(train, 1024)
        initial = [p.detach().clone() for p in params]

        @torch.no_grad()
        def set_step(delta, length):
            for p, original, change in zip(params, initial, delta):
                p.copy_(original + length*change)

        @torch.no_grad()
        def score():
            dist = policy.distribution(obs, factor)
            ratio = (dist.log_prob(actions).sum(-1)-batch['logp'][ids]).clamp(-20,20).exp()
            clipped = ratio.clamp(1-ppo_cfg['clip'], 1+ppo_cfg['clip'])
            surrogate = torch.minimum(ratio*advantage, clipped*advantage)
            behavior_kl = (torch.log(dist.stddev/batch['sigma'][ids]) +
                           (batch['sigma'][ids].square()+(batch['mean'][ids]-dist.mean).square())
                           /(2*dist.stddev.square())-.5).sum(-1).mean()
            return surrogate, behavior_kl, dist.mean, dist.stddev

        with torch.no_grad():
            base, _, base_mean, sigma = score()
            calibration = policy.distribution(batch['obs'][cal], batch['factor'][cal])
            def calibration_kl():
                trial = policy.actor(policy.norm(batch['obs'][cal]))
                return float(.5*((trial-calibration.mean)/calibration.stddev).square().sum(-1).mean())

            def calibrate(delta, target, maximum):
                set_step(delta, .01)
                return min(maximum, .01*math.sqrt(target/max(calibration_kl(), 1e-12)))

            random_direction = []
            for g in direction:
                noise = torch.randn(g.shape, generator=self.rng, device=self.device)
                random_direction.append(noise*(g.norm()/noise.norm().clamp_min(1e-12)))
            accepted = False
            try:
                step = calibrate(direction, cfg['increment_kl'], cfg['max_parameter_step'])
                set_step(direction, step)
                matched_kl = calibration_kl()
                random_step = calibrate(random_direction, matched_kl, 1.)
                set_step(random_direction, random_step)
                random_score, _, random_mean, _ = score()
                random_kl = float(.5*((random_mean-base_mean)/sigma).square().sum(-1).mean())
                set_step(direction, step)
                candidate, kl, mean, _ = score()
                increment = float(.5*((mean-base_mean)/sigma).square().sum(-1).mean())
                vs_base = lower_bound(candidate-base, ids % n, n)
                vs_random = lower_bound(candidate-random_score, ids % n, n)
                upper_base = lower_bound(base-candidate, ids % n, n)
                if upper_base is not None:
                    upper_base = -upper_base
                mode = cfg.get('acceptance', 'superiority')
                supported = direction_supported(mode, vs_base, vs_random, upper_base)
                trusted = (0 < increment <= 2*cfg['increment_kl'] and .5*increment <= random_kl <= 2*increment
                           and float(kl) <= 2*ppo_cfg['target_kl'])
                accepted = supported and trusted
            finally:
                if not accepted:
                    for p, original in zip(params, initial):
                        p.copy_(original)
        self.accepted += int(accepted)
        return dict(report, trials=self.trials, accepted=self.accepted, applied=accepted,
                    reason='accepted' if accepted else 'native_gate', imagined_return=float(objective.detach()),
                    gradient_norm=float(norm), gate_rows=len(ids), gate_worlds=len((ids%n).unique()),
                    acceptance=mode, passes_superiority=direction_supported('superiority', vs_base, vs_random, upper_base),
                    native_lcb_vs_ppo=vs_base, native_ucb_vs_ppo=upper_base, native_lcb_vs_random=vs_random,
                    incremental_kl=increment, random_incremental_kl=random_kl, behavior_kl=float(kl))

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.opt.state_dict(), rng=self.rng.get_state(),
                    model_steps=self.updates, trials=self.trials, accepted=self.accepted)

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.opt.load_state_dict(state['optimizer'])
        self.rng.set_state(state['rng'].cpu())
        self.updates, self.trials, self.accepted = state['model_steps'], state['trials'], state['accepted']
