"""FP32 statistics/integration; optional BF16 confined to MLP evaluation."""
from contextlib import contextmanager
import copy
import torch
from torch import nn
from torch.nn import functional as F
from .adapter import STATE_DIM, DELTA_DIM, CONTEXT_DIM, POLICY_DIMS


def mlp(inputs, hidden, outputs, norm=False):
    layers = []
    for width in hidden:
        layers.append(nn.Linear(inputs, width))
        if norm: layers.append(nn.LayerNorm(width))
        layers.append(nn.SiLU() if norm else nn.ELU())
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


def call(net, value, amp=False):
    with torch.autocast(value.device.type, dtype=torch.bfloat16, enabled=amp and value.is_cuda):
        return net(value).float()


def collection_noise(stage, scales):
    """Interleaved clean/noisy worlds keep both cohorts in the validation split."""
    noisy = torch.arange(len(stage), device=stage.device) % 2
    return torch.as_tensor(scales, device=stage.device)[stage] * noisy


class ExplorationNoise:
    """Unit-variance temporally correlated controls, restarted at each native boundary."""
    def __init__(self, reference, correlations):
        self.rho = reference.new_tensor(correlations)
        if self.rho.shape != (4,) or (self.rho.abs() >= 1).any():
            raise ValueError('Specify four exploration correlations with absolute value below one')
        self.previous = None

    def sample(self, stage, previous_boundary):
        noise = torch.randn((len(stage), 26), device=stage.device)
        if self.previous is not None:
            rho = self.rho[stage, None] * (~previous_boundary[:, None])
            noise = rho * self.previous + (1 - rho.square()).sqrt() * noise
        self.previous = noise
        return noise


class Norm(nn.Module):
    def __init__(self, width, floor=.1):
        super().__init__()
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('var', torch.ones(width))
        self.register_buffer('count', torch.zeros(()))
        self.floor = floor

    @torch.no_grad()
    def update(self, values, maximum=2e8):
        values = values.detach().reshape(-1, self.mean.numel()).float()
        if not len(values) or self.count >= maximum: return
        if not torch.isfinite(values).all(): raise FloatingPointError('Nonfinite normalization data')
        mean, var = values.mean(0), values.var(0, unbiased=False)
        count = len(values); total = self.count + count; delta = mean - self.mean
        self.var.copy_((self.var * self.count + var * count + delta.square() * self.count * count / total) / total)
        self.mean.add_(delta * count / total); self.count.copy_(total)

    def std(self):
        return self.var.clamp_min(self.floor ** 2).sqrt()

    def forward(self, values):
        return ((values - self.mean) / self.std()).clamp(-10, 10)


@contextmanager
def fixed_parameters(*modules):
    """Keep derivatives with respect to inputs while freezing parameter storage."""
    params = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in params: p.requires_grad_(False)
        yield
    finally:
        for p, flag in params: p.requires_grad_(flag)


class WorldModel(nn.Module):
    def __init__(self, adapter, hidden=(512, 512, 512), amp=True):
        super().__init__()
        self.adapter, self.amp = adapter, amp
        width = getattr(adapter, 'state_dim', STATE_DIM) + CONTEXT_DIM + 26
        delta_dim = getattr(adapter, 'delta_dim', DELTA_DIM)
        self.in_norm = Norm(width, .01)
        self.out_norm = Norm(delta_dim, .001)
        self.trunk = nn.Sequential(*mlp(width, hidden[:-1], hidden[-1], norm=True),
                                   nn.LayerNorm(hidden[-1]), nn.SiLU())
        self.dynamics = nn.Linear(hidden[-1], delta_dim)
        self.head = mlp(hidden[-1] + 20, (256, 128), 6)
        nn.init.zeros_(self.dynamics.weight); nn.init.zeros_(self.dynamics.bias)
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        # Unbiased BCE labels; do not inflate rare contact/success events.
        with torch.no_grad(): self.head[-1].bias[1:] = -3.

    def forward(self, frame, action, physical_reward=None, stage=None):
        command, cost = self.adapter.command(action, frame['stage'])
        hidden = call(self.trunk, self.in_norm(self.adapter.inputs(frame, command)), self.amp)
        delta = call(self.dynamics, hidden, self.amp) * self.out_norm.std() + self.out_norm.mean
        next_s = self.adapter.integrate(frame['s'], delta)
        heads = call(self.head, torch.cat((hidden, self.adapter.task_input(frame)), -1), self.amp)
        post = dict(frame, s=next_s)
        if 'target' in frame:
            post['target'] = command
        open_latch = physical_gate = None
        if physical_reward is None:
            dense = (.1 * heads[:, 0]).clamp(-.1, .2) - cost
        elif hasattr(physical_reward, 'transition'):
            dense, open_latch, physical_gate = physical_reward.transition(stage, post, action, frame['aux'])
        else:
            dense, open_latch = physical_reward(stage, post, action, frame['aux'][:, 4])
        aux, terminal, done = self.adapter.advance_aux(frame, next_s, heads[:, 1:].sigmoid(), open_latch, physical_gate)
        return dict(post, aux=aux), dense + terminal, done, heads


class WorldModels(nn.Module):
    """Known skill routes one complete model, not an uncertainty ensemble.

    Private members own their parameters AND normalization buffers. Initialize
    copies identically without consuming the collector's random stream, so a
    shared/private comparison can use the same initial policies and native data.
    """
    def __init__(self, adapter, hidden, amp, scope='shared', seed=0):
        super().__init__()
        if scope not in ('shared', 'per_stage'):
            raise ValueError('wm_scope must be shared or per_stage')
        self.scope = scope
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 53699)
            first = WorldModel(adapter, hidden, amp)
        self.members = nn.ModuleList([first] +
            [copy.deepcopy(first) for _ in range(3 if scope == 'per_stage' else 0)])

    def for_stage(self, stage):
        return self.members[stage if self.scope == 'per_stage' else 0]

    @property
    def in_norm(self):
        if self.scope != 'shared': raise ValueError('Private models have private input statistics')
        return self.members[0].in_norm

    @property
    def out_norm(self):
        if self.scope != 'shared': raise ValueError('Private models have private output statistics')
        return self.members[0].out_norm

    def scales(self, stage):
        return torch.stack([self.for_stage(k).out_norm.std() for k in range(4)])[stage]

    def forward(self, frame, action):
        if self.scope == 'shared': return self.members[0](frame, action)
        # Used for mixed-stage diagnostics. BPTT/fitting call for_stage directly.
        if ((frame['stage'] < 0) | (frame['stage'] > 3)).any():
            raise ValueError('Unknown world-model stage')
        next_s, next_aux = torch.zeros_like(frame['s']), torch.zeros_like(frame['aux'])
        reward, done = action.new_zeros(len(action)), action.new_zeros(len(action))
        heads = action.new_zeros(len(action), 6)
        for k, model in enumerate(self.members):
            ix = (frame['stage'] == k).nonzero().flatten()
            if not len(ix): continue
            sub = {name: value[ix] for name, value in frame.items()}
            predicted, r, d, h = model(sub, action[ix])
            next_s = next_s.index_copy(0, ix, predicted['s'])
            next_aux = next_aux.index_copy(0, ix, predicted['aux'])
            reward = reward.index_copy(0, ix, r); done = done.index_copy(0, ix, d)
            heads = heads.index_copy(0, ix, h)
        post = dict(frame, s=next_s, aux=next_aux)
        if 'target' in frame:
            post['target'], _ = self.members[0].adapter.command(action, frame['stage'])
        return post, reward, done, heads


class Policy(nn.Module):
    def __init__(self, width, ready_action, std, hidden=(512, 256, 128), amp=True):
        super().__init__()
        self.norm = Norm(width)
        self.actor = mlp(width, hidden, 26)
        self.critic_norm = Norm(width + 46)
        self.critic = mlp(width + 46, (256, 128), 1)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.amp = amp
        self.register_buffer('std', std.clone())
        nn.init.zeros_(self.actor[-1].weight)
        with torch.no_grad(): self.actor[-1].bias.copy_(ready_action)

    def forward(self, obs):
        # Absolute joint targets need milliradian precision. BF16 at the final
        # layer can quantize a 3-rad bias in increments larger than exploration.
        hidden = call(self.actor[:-1], self.norm(obs), self.amp)
        return self.actor[-1](hidden)

    def value(self, inputs, target=False):
        net = self.target_critic if target else self.critic
        hidden = call(net[:-1], self.critic_norm(inputs), self.amp)
        raw = net[-1](hidden).squeeze(-1)
        # Native dense <= .2, gamma=.995, and +40 is paid once before a skill
        # boundary. Therefore return <=40.2. Negative command costs are unbounded.
        return 40.2 - F.softplus(40.2 - raw)

    @torch.no_grad()
    def update_target(self, tau):
        for target, source in zip(self.target_critic.parameters(), self.critic.parameters()):
            target.lerp_(source, tau)


class Bundle(nn.Module):
    def __init__(self, adapter, ready, std, seed, amp=True):
        super().__init__()
        self.adapter = adapter
        self.policies = nn.ModuleList()
        for k, width in enumerate(POLICY_DIMS):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed + k)
                self.policies.append(Policy(width, ready[k] / adapter.scale[k], std[k], amp=amp))

    @torch.no_grad()
    def act_frame(self, frame, factor, deterministic=False, noise=None):
        action = frame['s'].new_empty(len(frame['s']), 26)
        for k, policy in enumerate(self.policies):
            mask = frame['stage'] == k
            if not mask.any(): continue
            sub = {name: value[mask] for name, value in frame.items()}
            mean = policy(self.adapter.observation(sub, k))
            if deterministic:
                proposal = mean
            else:
                epsilon = torch.randn_like(mean) if noise is None else noise[mask]
                proposal = mean + epsilon * policy.std * factor[mask, None]
            action[mask] = self.adapter.policy_action(sub, proposal)
        return action
