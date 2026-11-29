"""Ordinary PPO for ONE isolated skill. This is not the LHTB trainer."""
import math
import torch
from torch import nn
from torch.distributions import Normal
from ar5.ppo import gae


@torch.no_grad()
def collect_rollout(env, model, observation, horizon):
    """Keep the neural critic baseline separate from arbitrary reward logs.

    The tensors returned here are the actual production inputs to GAE/PPO.
    Reward diagnostics must never overwrite the stored pre-action value.
    """
    storage = [[] for _ in range(8)]
    term_batches = {}
    for _ in range(horizon):
        distribution = model.distribution(observation)
        action = distribution.sample()
        log_probability = distribution.log_prob(action).sum(-1)
        critic_value = model.value(observation)
        next_observation, reward, done, info = env.step(action)
        for name, term_value in info['terms'].items():
            term_batches.setdefault(name, []).append(torch.stack(
                (term_value.mean(), term_value.square().mean(), term_value.amax())).detach())
        samples = (observation, action, log_probability, critic_value, reward, done,
                   distribution.mean, distribution.stddev)
        for destination, tensor in zip(storage, samples):
            destination.append(tensor.detach())
        observation = next_observation
    return observation, tuple(torch.stack(s) for s in storage), info, term_batches


def mlp(inputs, outputs, output_gain):
    layers = []
    for width in (512,256,128):
        layer = nn.Linear(inputs,width)
        nn.init.orthogonal_(layer.weight,math.sqrt(2)); nn.init.zeros_(layer.bias)
        layers.extend((layer,nn.ELU())); inputs = width
    layer = nn.Linear(inputs,outputs)
    nn.init.orthogonal_(layer.weight,output_gain); nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers,layer)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, ready_action, initial_std, edge_noise_schedule=True):
        super().__init__()
        self.actor = mlp(obs_dim,26,.002)
        self.critic = mlp(obs_dim,1,1.)
        with torch.no_grad(): self.actor[-1].bias.copy_(ready_action)
        self.log_std = nn.Parameter(initial_std.log().repeat(3,1))
        self.register_buffer('initial_std',initial_std.clone())
        self.register_buffer('value_mean',torch.tensor(0.))
        self.register_buffer('value_scale',torch.tensor(1.))
        self.noise_ceiling_factor = 2.
        self.edge_noise_schedule = edge_noise_schedule

    def distribution(self, obs):
        stage = obs[:,-3:].argmax(-1)
        logstd = self.log_std.clamp((self.initial_std*.25).log(),
                                    (self.initial_std*self.noise_ceiling_factor).log())
        sigma = logstd.exp()[stage]
        if self.edge_noise_schedule:
            # Observation coordinates are in fixed physical units: 2*box_y
            # at 79 and 2*platform_y at 118. Refine over the final 100mm
            # before the edge, reaching a 6mm RMS budget 10mm beyond it.
            com_beyond_edge = .5*(obs[:,118]-obs[:,79])-.320
            fraction = ((com_beyond_edge+.100)/.110).clamp(0,1)
            smooth = fraction.square()*(3-2*fraction)
            factor = torch.where(stage==0,1-.8*smooth,1.)
            sigma = sigma*factor[:,None]
        return Normal(self.actor(obs),sigma)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)*self.value_scale+self.value_mean

    @torch.no_grad()
    def popart(self, returns, optimizer):
        old_mean,old_scale = self.value_mean.clone(),self.value_scale.clone()
        mean = .95*old_mean+.05*returns.mean()
        second = .95*(old_scale.square()+old_mean.square())+.05*returns.square().mean()
        scale = (second-mean.square()).clamp_min(.25).sqrt()
        head = self.critic[-1]
        head.weight.mul_(old_scale/scale)
        head.bias.copy_((old_scale*head.bias+old_mean-mean)/scale)
        self.value_mean.copy_(mean); self.value_scale.copy_(scale)
        for p in head.parameters(): optimizer.state.pop(p,None)


class PPO:
    def __init__(self, model, minibatch=4096, epochs=5, actor_lr=5e-5):
        self.model,self.minibatch,self.epochs = model,minibatch,epochs
        self.base_lr,self.actor_lr = actor_lr,actor_lr
        self.actor_params = list(model.actor.parameters())+[model.log_std]
        self.actor_opt = torch.optim.Adam(self.actor_params,lr=actor_lr,eps=1e-5)
        self.critic_opt = torch.optim.Adam(model.critic.parameters(),lr=3e-4,eps=1e-5)

    def update(self,batch,iteration):
        obs,actions,old_lp,old_values,advantages,returns,old_mu,old_sigma = batch
        advantages = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-4)
        self.model.popart(returns,self.critic_opt)
        entropy_coef = .001*max(0.,1-iteration/500)
        actor_stopped = False
        stats = []; actor_steps = 0
        for _ in range(self.epochs):
            for ix in torch.randperm(len(obs),device=obs.device).split(self.minibatch):
                dist = self.model.distribution(obs[ix])
                kl = (torch.log(dist.stddev/old_sigma[ix])+
                    (old_sigma[ix].square()+(old_mu[ix]-dist.mean).square())/(2*dist.stddev.square())-.5).sum(-1).mean()
                if kl.detach() > .025: actor_stopped = True
                policy = torch.zeros((),device=obs.device)
                entropy = dist.entropy().sum(-1).mean()
                if not actor_stopped:
                    ratio = (dist.log_prob(actions[ix]).sum(-1)-old_lp[ix]).clamp(-20,20).exp()
                    policy = -torch.minimum(ratio*advantages[ix],ratio.clamp(.8,1.2)*advantages[ix]).mean()
                    loss = policy-entropy_coef*entropy
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite actor loss')
                    self.actor_opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(self.actor_params,1.); self.actor_opt.step()
                    actor_steps += 1
                value = self.model.value(obs[ix])
                clipped = old_values[ix]+(value-old_values[ix]).clamp(-.2*self.model.value_scale,.2*self.model.value_scale)
                error = torch.maximum((value-returns[ix]).square(),(clipped-returns[ix]).square())
                loss_v = error.mean()/self.model.value_scale.square()
                if not torch.isfinite(loss_v): raise RuntimeError('Nonfinite critic loss')
                self.critic_opt.zero_grad(set_to_none=True); loss_v.backward()
                nn.utils.clip_grad_norm_(self.model.critic.parameters(),1.); self.critic_opt.step()
                stats.append((float(policy.detach()),float(loss_v.detach()),float(kl.detach()),float(entropy.detach())))
        maximum_kl = max((s[2] for s in stats),default=0.)
        if maximum_kl > .05: self.actor_lr = max(5e-6,self.actor_lr/1.5)
        elif maximum_kl < .0125: self.actor_lr = min(self.base_lr,self.actor_lr*1.05)
        for group in self.actor_opt.param_groups: group['lr'] = self.actor_lr
        self.model.noise_ceiling_factor = 2.-.8*min(1.,iteration/1500)
        with torch.no_grad():
            self.model.log_std.clamp_((self.model.initial_std*.25).log(),
                (self.model.initial_std*self.model.noise_ceiling_factor).log())
        mean = torch.tensor(stats).mean(0).tolist() if stats else [0.,0.,0.,0.]
        return dict(policy_loss=mean[0],value_loss=mean[1],kl=mean[2],entropy=mean[3],
                    kl_max=maximum_kl,actor_steps=actor_steps,actor_lr=self.actor_lr,
                    entropy_coef=entropy_coef,value_scale=float(self.model.value_scale))
