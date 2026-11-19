"""Persistent native contact windows. Supervised dynamics and policy data have different sources."""

import torch
from torch.nn import functional as F
from .adapter import AUX_DIM

FRAME = ('s', 'aux', 'c', 'ref', 'stage', 'target')


class ContactReplay:
    def __init__(self, payload, device, seed):
        self.manifest = payload['manifest']
        self.device = torch.device(device)
        self.data = {name: value.to(device) for name, value in payload['data'].items()}
        self.steps, self.worlds = self.data['boundary'].shape
        self.capacity = self.steps
        self.train_worlds = self.manifest['train_worlds']
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        t = torch.arange(self.steps, device=device)[:, None]
        prior_end = torch.zeros_like(self.data['boundary'])
        prior_end[1:] = self.data['boundary'][:-1]
        self.episode_start = torch.where(prior_end, t, 0).cummax(0).values
        s = self.data['next_s']
        gate = self.data['events'][..., 0].bool()
        lost = torch.zeros_like(gate)
        lost[1:] = gate[:-1] & ~prior_end[1:] & ~gate[1:]
        weight = self.data['c'][..., 7] * 9.81
        edge = self.data['c'][..., 1] - 0.320 - s[..., 93]
        near = torch.where(
            self.data['stage'] == 0,
            (edge > -0.03) & (s[..., 108] > 0.05 * weight),
            self.data['next_aux'][..., 4].bool() & (s[..., 108] > 0.05 * weight),
        )
        self.classes = (gate, lost, near & ~gate & ~lost, ~(gate | lost | near))
        self.cache = {}
        self.actor_contact_pools = None
        self.policy_mode = 6

    def verify_controls(self, adapter, settings):
        if self.manifest['version'] >= 2:
            if any(self.manifest[k] != settings[k] for k in ('arm_step_rad', 'hand_step_rad')):
                raise ValueError('Contact archive and online controller limits differ')
            return
        # V1 did not serialize slew settings. Its bounded U4000 cohort reaches
        # both limits. Inspect actual executed increments without re-running the actor.
        worlds = torch.arange(self.train_worlds, device=self.device)
        clean = worlds[(worlds // 2) % 8 == 6]
        executed = self.data['action'][:, clean] * adapter.scale[self.data['stage'][:, clean]]
        delta = (
            executed.clamp(adapter.limits[:, 0], adapter.limits[:, 1]) - self.data['target'][:, clean]
        ).abs()
        arms = torch.arange(26, device=self.device) % 13 < 7
        for mask, name in ((arms, 'arm_step_rad'), (~arms, 'hand_step_rad')):
            largest = float(delta[..., mask].max())
            if not 0.95 * settings[name] <= largest <= settings[name] + 1.0e-4:
                raise ValueError(f'V1 logged {name} differs from requested controller')

    def _pools(self, stage, length, validation, clean, stratify, ending):
        key = stage, length, validation, self.policy_mode if clean else None, stratify, ending
        if key in self.cache:
            return self.cache[key]
        t = torch.arange(self.steps, device=self.device)[:, None]
        w = torch.arange(self.worlds, device=self.device)
        mask = self.data['valid'].bool() & ((w >= self.train_worlds) == validation)
        if stage is not None:
            mask &= self.data['stage'] == stage
        if clean:
            mask &= ((w // 2) % 8 == self.policy_mode) & ~self.data['teacher']
        if ending:
            mask &= t - self.episode_start >= length - 1
        else:
            mask &= t <= self.steps - length
        pools = [(mask & c).nonzero() for c in self.classes] if stratify else [mask.nonzero()]
        self.cache[key] = pools
        return pools

    def _sample(self, pools, count, rng):
        pools = [p for p in pools if len(p)]
        if not pools:
            return None
        selected = []
        for i, pool in enumerate(pools):
            n = count // len(pools) + int(i < count % len(pools))
            selected.append(pool[torch.randint(len(pool), (n,), device=self.device, generator=rng)])
        return torch.cat(selected).unbind(1)

    def _read(self, start, world, length):
        time = start[None] + torch.arange(length, device=self.device)[:, None]
        rows = {k: v[time, world[None]] for k, v in self.data.items()}
        for name in ('aux', 'next_aux'):
            rows[name] = F.pad(rows[name], (0, AUX_DIM - rows[name].shape[-1]))
        return rows

    def windows(self, count, length, validation=False, stage=None, deterministic_only=False):
        pools = self._pools(stage, length, validation, deterministic_only, not deterministic_only, False)
        sample = self._sample(pools, count, self.rng)
        if sample is None:
            return None
        t, w = sample
        if not deterministic_only:
            offset = torch.randint(length, t.shape, device=self.device, generator=self.rng)
            t = torch.maximum(t - offset, self.episode_start[t, w])
        return self._read(t, w, length)

    def validation_window(self, stage, horizon, count, seed):
        pools = self._pools(stage, horizon, True, False, True, True)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        sample = self._sample(pools, count, rng)
        if sample is None:
            raise ValueError('No independent native validation windows')
        t, w = sample
        return self._read(t - horizon + 1, w, horizon)

    def prioritize_learner_contact(self):
        """Use only bounded learner states known before the first imagined control."""
        world = torch.arange(self.worlds, device=self.device)
        keep = (world < self.train_worlds) & ((world // 2) % 8 == self.policy_mode)
        keep = keep & self.data['valid'].bool() & ~self.data['teacher'] & (self.data['stage'] == 1)
        s = self.data['s']
        weight = self.data['c'][..., 7] * 9.81
        latched = self.data['aux'][..., 4].bool()
        support = latched & (s[..., 107] > 0.07 * weight) & (s[..., 108] > 0.10 * weight)
        time = torch.arange(self.steps, device=self.device)[:, None]
        last_support = torch.where(support, time, -100).cummax(0).values
        recent_loss = ~support & (last_support >= self.episode_start) & (time - last_support <= 8)
        near = latched & ~support & ~recent_loss
        classes = (support, recent_loss, near, ~(support | recent_loss | near))
        self.actor_contact_pools = [(keep & c).nonzero() for c in classes]
        return {
            k: len(v)
            for k, v in zip(('bilateral', 'recent_loss', 'opened', 'other'), self.actor_contact_pools)
        }

    def starts(self, stage, count, deterministic_only=True):
        # Actor starts always come from the matching deterministic learner in the training partition.
        pools = self._pools(stage, 1, False, True, True, False)
        if stage == 1 and self.actor_contact_pools is not None:
            pools = self.actor_contact_pools
        sample = self._sample(pools, count, self.rng)
        if sample is None:
            return None
        window = self._read(*sample, 1)
        return {k: window[k][0] for k in FRAME}
