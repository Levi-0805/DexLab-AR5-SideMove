"""Duration probes never replace strict three-second model selection."""
from dataclasses import dataclass, asdict

@dataclass
class HoldingCurriculum:
    stage: int = 0
    consecutive: int = 0
    durations = (.5, 1., 2., 3.)
    deadlines = (.20, .35, .50)

    @property
    def seconds(self): return self.durations[self.stage]

    def update(self, score, budget_fraction):
        if self.stage == 3: return None
        self.consecutive = self.consecutive+1 if score >= .85 else 0
        reason = 'mastery' if self.consecutive >= 2 else None
        if budget_fraction >= self.deadlines[self.stage]: reason = reason or 'budget_deadline'
        if reason:
            self.stage += 1; self.consecutive = 0
        return reason

    def state_dict(self): return asdict(self)
