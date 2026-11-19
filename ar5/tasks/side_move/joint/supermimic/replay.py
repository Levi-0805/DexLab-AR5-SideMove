"""Time/world ring with exact native terminal records and world-wise validation."""
import torch


class Replay:
    def __init__(self, capacity, worlds, device, validation_fraction=.05):
        if capacity < 2 or worlds < 4: raise ValueError('Replay needs >=2 steps and >=4 worlds')
        self.capacity, self.worlds, self.device = capacity, worlds, device
        self.train_worlds = max(1, min(worlds - 1, int(worlds * (1 - validation_fraction))))
        self.data = {}; self.steps = 0

    def add(self, record):
        if not self.data:
            self.data = {key: torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device)
                         for key, value in record.items()}
        if set(record) != set(self.data): raise ValueError('Replay schema changed')
        slot = self.steps % self.capacity
        for key, value in record.items(): self.data[key][slot].copy_(value.detach())
        self.steps += 1

    def indices(self, count, length=1, validation=False, stage=None, deterministic_only=False):
        low, high = max(0, self.steps - self.capacity), self.steps - length + 1
        if low >= high: raise ValueError('Not enough contiguous replay steps')
        candidates = count * 32 if stage is not None or deterministic_only else count
        t = torch.randint(low, high, (candidates,), device=self.device)
        lo, hi = (self.train_worlds, self.worlds) if validation else (0, self.train_worlds)
        w = torch.randint(lo, hi, (candidates,), device=self.device)
        selected = torch.ones(candidates, dtype=torch.bool, device=self.device)
        if stage is not None: selected &= self.data['stage'][t % self.capacity, w] == stage
        if deterministic_only:
            selected &= self.data['noise_scale'][t % self.capacity, w] == 0
        if stage is not None or deterministic_only:
            selected &= self.data['valid'][t % self.capacity, w].bool()
            selected = selected.nonzero().flatten()
            if not len(selected): return None
            selected = selected[torch.arange(count, device=self.device) % len(selected)]
            t, w = t[selected], w[selected]
        return t, w

    def windows(self, count, length, validation=False, stage=None, deterministic_only=False):
        ix = self.indices(count, length, validation, stage, deterministic_only)
        if ix is None: return None
        t, w = ix
        times = (t[None] + torch.arange(length, device=self.device)[:, None]) % self.capacity
        return {key: value[times, w[None]] for key, value in self.data.items()}

    def starts(self, stage, count, deterministic_only=True):
        # Sample replay states without relying on transient scene occupancy.
        ix = self.indices(count, stage=stage, deterministic_only=deterministic_only)
        if ix is None: return None
        t, w = ix
        return {key: self.data[key][t % self.capacity, w]
                for key in ('s', 'aux', 'c', 'ref', 'stage', 'target') if key in self.data}

    @property
    def bytes(self):
        return sum(v.numel() * v.element_size() for v in self.data.values())
