"""The validated PPO optimizer with four explicit skill labels."""
import torch
from torch import nn
from torch.distributions import Normal
from ..stage1_probe.ppo import ActorCritic as ThreeStageActorCritic, PPO, collect_rollout, gae


class ActorCritic(ThreeStageActorCritic):
    def __init__(self, obs_dim, ready_action, initial_std):
        super().__init__(obs_dim, ready_action, initial_std, edge_noise_schedule=False)
        self.log_std = nn.Parameter(initial_std.log().repeat(4,1))

    def distribution(self, obs):
        stage=obs[:,-4:].argmax(-1)
        logstd=self.log_std.clamp((self.initial_std*.25).log(),
                                 (self.initial_std*self.noise_ceiling_factor).log())
        return Normal(self.actor(obs),logstd.exp()[stage])
