"""Ordinary PPO with slower entropy/noise annealing for contact acquisition."""
from ..lift_probe.ppo import ActorCritic, collect_rollout, gae
from ..stage1_probe.ppo import PPO as OriginalPPO


class PPO(OriginalPPO):
    def update(self, batch, iteration):
        # In this frozen optimizer iteration controls only these two schedules:
        # entropy .001 -> 0 at U1000, noise upper bound 2x -> 1.2x at U3000.
        # Losses, minibatches, epochs, KL and optimizer updates are unchanged.
        return super().update(batch, iteration/2.)
