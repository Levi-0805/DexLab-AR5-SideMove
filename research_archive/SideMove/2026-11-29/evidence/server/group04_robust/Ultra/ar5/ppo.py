"""Factorized bilateral actors, privileged team critic and clipped PPO/GAE.

Running value scale uses PopArt output preservation at rollout boundaries.
Gaussian raw samples are retained for likelihoods, including saturated targets.
"""
import math
import torch
from torch import nn
from torch.distributions import Normal

def mlp(inputs, outputs):
    layers = []
    for a,b in zip([inputs,256,256,256], [256,256,256,outputs]):
        linear = nn.Linear(a,b); nn.init.orthogonal_(linear.weight, math.sqrt(2)); nn.init.zeros_(linear.bias)
        layers.append(linear)
        if b != outputs: layers.append(nn.ELU())
    return nn.Sequential(*layers)

class ActorCritic(nn.Module):
    def __init__(self, ready_action, initial_std, action_scale=None):
        super().__init__()
        self.actors = nn.ModuleList([mlp(150,13), mlp(150,13)])
        self.critic = mlp(172,1)
        for actor, bias in zip(self.actors, ready_action.chunk(2)):
            nn.init.orthogonal_(actor[-1].weight,.002)
            with torch.no_grad(): actor[-1].bias.copy_(bias)
        nn.init.orthogonal_(self.critic[-1].weight,1.)
        self.log_std = nn.Parameter(initial_std.log().clone())
        self.register_buffer('initial_std', initial_std.clone())
        # Preserve the 150/172 public interfaces. Normalize inside the model
        # so the absolute ready commands do not amplify the first PPO step.
        scale = torch.ones(150,device=ready_action.device)
        scale[:104] = 1/math.pi
        if action_scale is not None: scale[104:130] = action_scale/math.pi
        scale[148] = 10.
        self.register_buffer('obs_scale',scale)
        self.register_buffer('value_scale', torch.tensor(100.))
        self.register_buffer('value_mean', torch.tensor(0.))
        self.noise_ceiling_factor = 2.5

    def distribution(self, obs):
        mean = torch.cat([actor(obs*self.obs_scale) for actor in self.actors],-1)
        log_std = self.log_std.clamp((self.initial_std*.15).log(), (self.initial_std*self.noise_ceiling_factor).log())
        return Normal(mean,log_std.exp())

    def value(self, state):
        normalized=torch.cat((state[:,:150]*self.obs_scale,state[:,150:]),-1)
        return self.critic(normalized).squeeze(-1)*self.value_scale+self.value_mean

    def update_value_scale(self, returns, optimizer):
        old_scale, old_mean = self.value_scale.clone(), self.value_mean.clone()
        mean = .95*old_mean + .05*returns.mean()
        # Smooth raw second moment, avoiding dependence on a single minibatch.
        second = .95*(old_scale.square()+old_mean.square())+.05*returns.square().mean()
        scale = (second-mean.square()).clamp_min(1.).sqrt()
        head = self.critic[-1]
        factor = old_scale/scale
        with torch.no_grad():
            head.weight.mul_(factor); head.bias.copy_((old_scale*head.bias+old_mean-mean)/scale)
            self.value_scale.copy_(scale); self.value_mean.copy_(mean)
        # Changing coordinates invalidates Adam moments for this output head.
        for p in head.parameters(): optimizer.state.pop(p,None)

def gae(rewards, values, dones, final_value, gamma, lam):
    advantage = torch.zeros_like(rewards); running = torch.zeros_like(final_value)
    for t in reversed(range(len(rewards))):
        next_value = final_value if t == len(rewards)-1 else values[t+1]
        alive = 1-dones[t].float()
        delta = rewards[t]+gamma*next_value*alive-values[t]
        running = delta+gamma*lam*alive*running
        advantage[t] = running
    return advantage, advantage+values

class PPO:
    def __init__(self, model, total_updates, minibatch=8192, epochs=5):
        self.model = model; self.total_updates = total_updates
        self.minibatch = minibatch; self.epochs = epochs
        self.optimizer = torch.optim.Adam([
            dict(params=list(model.actors.parameters())+[model.log_std],lr=3e-5,role='actor'),
            dict(params=model.critic.parameters(),lr=3e-4,role='critic')],eps=1e-5)

    def update(self, batch, iteration):
        obs,state,action,old_logp,old_value,adv,returns = batch
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        self.model.update_value_scale(returns,self.optimizer)
        progress = iteration/max(1,self.total_updates)
        lr = 3e-4+(5e-5-3e-4)*progress
        entropy_coefficient = .001*max(0.,1-iteration/300)
        actor_lr=3e-5+(5e-6-3e-5)*progress
        for group in self.optimizer.param_groups: group['lr'] = actor_lr if group['role']=='actor' else lr
        metrics = []
        stop = False
        for _ in range(self.epochs):
            for idx in torch.randperm(len(obs),device=obs.device).split(self.minibatch):
                distribution = self.model.distribution(obs[idx])
                logp = distribution.log_prob(action[idx]).sum(-1)
                logratio = logp-old_logp[idx]; ratio = logratio.exp()
                approximate_kl = ((ratio-1)-logratio).mean()
                if float(approximate_kl.detach()) > .04:
                    stop = True
                    break
                loss_policy = -torch.minimum(ratio*adv[idx], ratio.clamp(.8,1.2)*adv[idx]).mean()
                predicted = self.model.value(state[idx])
                value_clipped = old_value[idx] + (predicted-old_value[idx]).clamp(-.2*self.model.value_scale,.2*self.model.value_scale)
                loss_value = torch.maximum((predicted-returns[idx]).square(), (value_clipped-returns[idx]).square()).mean()/self.model.value_scale.square()
                entropy = distribution.entropy().sum(-1).mean()
                loss = loss_policy + .5*loss_value-entropy_coefficient*entropy
                if not torch.isfinite(loss): raise RuntimeError('Non-finite PPO loss')
                self.optimizer.zero_grad(set_to_none=True); loss.backward()
                gradient = nn.utils.clip_grad_norm_(self.model.parameters(),.5)
                if not torch.isfinite(gradient): raise RuntimeError('Non-finite PPO gradient')
                self.optimizer.step()
                metrics.append(torch.stack((loss_policy.detach(),loss_value.detach(), ((ratio-1)-logratio).mean().detach(),entropy.detach())))
            if stop: break
        # Smoothly narrow maximum exploration only between rollouts, keeping
        # one consistent distribution for collection and every PPO epoch.
        self.model.noise_ceiling_factor = 2.5-1.3*min(1.,iteration/800)
        with torch.no_grad():
            self.model.log_std.clamp_((self.model.initial_std*.15).log(),
                                     (self.model.initial_std*self.model.noise_ceiling_factor).log())
        p,v,k,e = torch.stack(metrics).mean(0).tolist()
        return dict(policy_loss=p,value_loss=v,kl=k,entropy=e,entropy_coefficient=entropy_coefficient,actor_lr=actor_lr,critic_lr=lr,kl_early_stop=stop,
                    value_scale=float(self.model.value_scale))
