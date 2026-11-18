"""Four private MLP/Adam/normalization/PopArt learners in one PPO bundle."""
import copy
import torch
from torch import nn
from torch.distributions import Normal
from ..stage1_probe.ppo import ActorCritic as OriginalActorCritic, mlp


class FeatureNorm(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('count',torch.tensor(1e-4))
        self.register_buffer('mean',torch.zeros(width))
        self.register_buffer('var',torch.ones(width))

    @torch.no_grad()
    def update(self,obs):
        if not len(obs):return
        count=len(obs);mean=obs.mean(0);var=obs.var(0,unbiased=False)
        delta=mean-self.mean;total=self.count+count
        self.var.copy_((self.var*self.count+var*count+delta.square()*self.count*count/total)/total)
        self.mean.add_(delta*count/total);self.count.copy_(total)

    def forward(self,obs):
        physical=((obs[:,:-4]-self.mean)/self.var.sqrt().clamp_min(.10)).clamp(-10,10)
        return torch.cat((physical,obs[:,-4:]),-1)


class PrivatePolicy(OriginalActorCritic):
    def __init__(self,obs_dim,ready_action,std):
        super().__init__(obs_dim,ready_action,std,edge_noise_schedule=False)
        self.log_std=nn.Parameter(std.log().clone())
        self.norm=FeatureNorm(obs_dim-4)

    def distribution(self,obs,factor=None):
        sigma=self.log_std.clamp((self.initial_std*.25).log(),
                                 (self.initial_std*self.noise_ceiling_factor).log()).exp()
        if factor is not None:sigma=sigma*factor[:,None]
        return Normal(self.actor(self.norm(obs)),sigma)

    def value(self,obs):
        return self.critic(self.norm(obs)).squeeze(-1)*self.value_scale+self.value_mean


class SelectCompact(nn.Module):
    def __init__(self, indices):
        super().__init__()
        self.register_buffer('indices', torch.tensor(indices, dtype=torch.long))

    def forward(self, observation):
        return observation.index_select(-1, self.indices)


class CompactActorPolicy(PrivatePolicy):
    """Use exactly the WM actor coordinates and retain the native PPO critic."""
    def __init__(self, obs_dim, ready_action, std, stage):
        from .supermimic.adapter import OBS_DIM, POLICY_INDICES
        native_width = obs_dim - OBS_DIM
        super().__init__(native_width, ready_action, std)
        self.native_width = native_width
        self.norm = FeatureNorm(obs_dim-4)
        indices = [native_width-4+i for i in POLICY_INDICES[stage]]
        actor = mlp(len(indices), 26, .002)
        with torch.no_grad():
            actor[-1].bias.copy_(ready_action)
        self.actor = nn.Sequential(SelectCompact(indices), *actor)

    def value(self, obs):
        normal = self.norm(obs)
        native = torch.cat((normal[:, :self.native_width-4], normal[:, -4:]), -1)
        return self.critic(native).squeeze(-1)*self.value_scale+self.value_mean


def private_policy(obs_dim, ready_action, std, stage, compact_actor):
    if compact_actor:
        return CompactActorPolicy(obs_dim, ready_action, std, stage)
    return PrivatePolicy(obs_dim, ready_action, std)


class IndependentBundle(nn.Module):
    def __init__(self,obs_dim,ready,scale,std,seed=20261115,compact_actor=False):
        super().__init__()
        self.policies=nn.ModuleList()
        for k in range(4):
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed+k)
                self.policies.append(private_policy(obs_dim,ready[k]/scale[k],std[k],k,compact_actor))

    @torch.no_grad()
    def act(self,obs,factor,deterministic=False):
        stage=obs[:,-4:].argmax(-1)
        action=obs.new_empty(len(obs),26);lp=obs.new_empty(len(obs));value=lp.clone()
        mean=action.clone();sigma=action.clone()
        for k,p in enumerate(self.policies):
            ids=stage==k
            if not ids.any():continue
            d=p.distribution(obs[ids],factor[ids]);a=d.mean if deterministic else d.sample()
            action[ids]=a;lp[ids]=d.log_prob(a).sum(-1);value[ids]=p.value(obs[ids])
            mean[ids]=d.mean;sigma[ids]=d.stddev
        return action,lp,value,mean,sigma

    @torch.no_grad()
    def value(self,obs):
        stage=obs[:,-4:].argmax(-1);result=obs.new_empty(len(obs))
        for k,p in enumerate(self.policies):
            ids=stage==k
            if ids.any():result[ids]=p.value(obs[ids])
        return result


def gae(rewards,values,boundaries,last_value,gamma=.995,lam=.95):
    result=torch.empty_like(rewards);advantage=torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        future=last_value if t==len(rewards)-1 else values[t+1]
        alive=(~boundaries[t]).float()
        delta=rewards[t]+gamma*alive*future-values[t]
        advantage=delta+gamma*lam*alive*advantage;result[t]=advantage
    return result,result+values


class IndependentPPO:
    def __init__(self,bundle,cfg):
        self.bundle,self.cfg=bundle,cfg
        self.base_lrs=cfg.get('actor_lr_by_stage',[cfg['actor_lr']]*4)
        self.min_lrs=cfg.get('min_actor_lr_by_stage',[5e-6]*4)
        self.actor_params=[list(p.actor.parameters())+[p.log_std] for p in bundle.policies]
        self.actor_opts=[torch.optim.Adam(v,lr=self.base_lrs[k],eps=1e-5) for k,v in enumerate(self.actor_params)]
        self.critic_opts=[torch.optim.Adam(p.critic.parameters(),lr=cfg['critic_lr'],eps=1e-5) for p in bundle.policies]
        self.samples=torch.zeros(4,dtype=torch.long)
        self.actor_steps=torch.zeros(4,dtype=torch.long)
        self.critic_steps=torch.zeros_like(self.actor_steps)
        self.reward_second=torch.ones(4,device=next(bundle.parameters()).device)

    def update(self,batch):
        cfg=self.cfg;stage=batch['obs'][:,-4:].argmax(-1);result={}
        for k,p in enumerate(self.bundle.policies):
            ids=(stage==k).nonzero().flatten()
            if not len(ids):continue
            self.samples[k]+=len(ids)
            equivalent=float(self.samples[k])/131072
            entropy_coef=.001*max(0.,1-equivalent/500.)
            actor_opt,critic_opt=self.actor_opts[k],self.critic_opts[k]
            minimum_lr=self.min_lrs[k]
            p.popart(batch['returns'][ids],critic_opt)
            advantages=batch['advantage'][ids]
            advantages=(advantages-advantages.mean())/advantages.std(unbiased=False).clamp_min(1e-4)
            actor_stopped=False;actor_steps=critic_steps=0;observed_kl=[];losses=[]
            rollbacks=0;accepted_kl=[]
            for _ in range(cfg['epochs']):
                for local in torch.randperm(len(ids),device=ids.device).split(cfg['minibatch']):
                    ix=ids[local];obs=batch['obs'][ix]
                    dist=p.distribution(obs,batch['factor'][ix])
                    kl=(torch.log(dist.stddev/batch['sigma'][ix])+
                        (batch['sigma'][ix].square()+(batch['mean'][ix]-dist.mean).square())/(2*dist.stddev.square())-.5).sum(-1).mean()
                    observed_kl.append(float(kl.detach()))
                    if kl.detach()>cfg['target_kl']:actor_stopped=True
                    policy=obs.new_zeros(())
                    if not actor_stopped:
                        parameters=[v.detach().clone() for v in self.actor_params[k]]
                        optimizer=copy.deepcopy(actor_opt.state_dict());accepted=False
                        trial_lr=actor_opt.param_groups[0]['lr']
                        for attempt in range(6):
                            dist=p.distribution(obs,batch['factor'][ix])
                            ratio=(dist.log_prob(batch['action'][ix]).sum(-1)-batch['logp'][ix]).clamp(-20,20).exp()
                            policy=-torch.minimum(ratio*advantages[local],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*advantages[local]).mean()
                            loss=policy-entropy_coef*dist.entropy().sum(-1).mean()
                            if not torch.isfinite(loss):raise RuntimeError('Nonfinite private Actor loss')
                            actor_opt.zero_grad(set_to_none=True);loss.backward()
                            nn.utils.clip_grad_norm_(self.actor_params[k],1.);actor_opt.step()
                            with torch.no_grad():
                                after=p.distribution(obs,batch['factor'][ix])
                                post=(torch.log(after.stddev/batch['sigma'][ix])+
                                    (batch['sigma'][ix].square()+(batch['mean'][ix]-after.mean).square())/(2*after.stddev.square())-.5).sum(-1).mean()
                            if torch.isfinite(post) and post<=2*cfg['target_kl']:
                                accepted=True;actor_steps+=1;accepted_kl.append(float(post))
                                if post>cfg['target_kl']:actor_stopped=True
                                break
                            with torch.no_grad():
                                for param,old in zip(self.actor_params[k],parameters):param.copy_(old)
                            actor_opt.load_state_dict(optimizer);rollbacks+=1
                            if trial_lr<=minimum_lr:
                                for group in actor_opt.param_groups:group['lr']=trial_lr
                                break
                            trial_lr=max(minimum_lr,trial_lr*.5)
                            for group in actor_opt.param_groups:group['lr']=trial_lr
                        if not accepted:actor_stopped=True;policy=obs.new_zeros(())
                    value=p.value(obs)
                    clipped=batch['value'][ix]+(value-batch['value'][ix]).clamp(-cfg['clip']*p.value_scale,cfg['clip']*p.value_scale)
                    error=torch.maximum((value-batch['returns'][ix]).square(),(clipped-batch['returns'][ix]).square())
                    loss_v=error.mean()/p.value_scale.square()
                    if not torch.isfinite(loss_v):raise RuntimeError('Nonfinite private Critic loss')
                    critic_opt.zero_grad(set_to_none=True);loss_v.backward()
                    nn.utils.clip_grad_norm_(p.critic.parameters(),1.);critic_opt.step();critic_steps+=1
                    losses.append((float(policy.detach()),float(loss_v.detach())))
            maximum=max(observed_kl,default=0.);lr=actor_opt.param_groups[0]['lr']
            if maximum>2*cfg['target_kl']:lr=max(minimum_lr,lr/1.5)
            elif maximum<.5*cfg['target_kl']:lr=min(self.base_lrs[k],lr*1.05)
            for group in actor_opt.param_groups:group['lr']=lr
            p.noise_ceiling_factor=2.-.8*min(1.,equivalent/1500.)
            with torch.no_grad():
                p.log_std.clamp_((p.initial_std*.25).log(),(p.initial_std*p.noise_ceiling_factor).log())
                # Observation statistics are fitted once to the mixed seed
                # cohort. Freezing prevents a normalization update bypassing
                # the trust-region guard on the robot's narrow joint noise.
                raw=batch['raw_reward'][ids]
                self.reward_second[k].lerp_(raw.square().mean().clamp_min(.25),.01)
            self.actor_steps[k]+=actor_steps;self.critic_steps[k]+=critic_steps
            result[k]=dict(samples=len(ids),total_samples=int(self.samples[k]),probe_equivalent_updates=equivalent,
                actor_steps=actor_steps,critic_steps=critic_steps,actor_lr=lr,entropy_coef=entropy_coef,
                actor_early_stopped=actor_stopped,kl_max=maximum,kl_mean=sum(observed_kl)/len(observed_kl),
                actor_rollbacks=rollbacks,accepted_post_kl_max=max(accepted_kl,default=0.),
                policy_loss=sum(v[0] for v in losses)/len(losses),value_loss=sum(v[1] for v in losses)/len(losses),
                value_mean=float(p.value_mean),value_scale=float(p.value_scale),reward_rms=float(self.reward_second[k].sqrt()),
                noise_ceiling_factor=p.noise_ceiling_factor)
        return result

    def state_dict(self):
        return dict(actor_optimizers=[p.state_dict() for p in self.actor_opts],critic_optimizers=[p.state_dict() for p in self.critic_opts],
            samples=self.samples,actor_steps=self.actor_steps,critic_steps=self.critic_steps,reward_second=self.reward_second,
            noise_ceiling=[p.noise_ceiling_factor for p in self.bundle.policies])

    def load_state_dict(self,state):
        for opt,s in zip(self.actor_opts,state['actor_optimizers']):opt.load_state_dict(s)
        for opt,s in zip(self.critic_opts,state['critic_optimizers']):opt.load_state_dict(s)
        for key in ('samples','actor_steps','critic_steps'):setattr(self,key,state[key].cpu())
        self.reward_second.copy_(state['reward_second'])
        for p,v in zip(self.bundle.policies,state['noise_ceiling']):p.noise_ceiling_factor=v
