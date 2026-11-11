"""Small parameterised-action MP-DQN with duration-correct Double-DQN targets.

Multi-pass diagonal Q construction follows Bester et al. (2019) and the
user-owned PA-MDP cb7254b. Native batched simulation/replay are AR5 additions.
"""
import copy
import torch
from torch import nn


def mlp(width,out,hidden=(256,256,128)):
    layers=[]
    for h in hidden:layers.extend((nn.Linear(width,h),nn.ELU()));width=h
    layers.append(nn.Linear(width,out))
    return nn.Sequential(*layers)


def smdp_target(reward,discount,done,bootstrap):
    return reward+discount*(~done)*bootstrap


class MultiPassQ(nn.Module):
    def __init__(self,width):
        super().__init__();self.net=mlp(width+4,4)
        nn.init.normal_(self.net[-1].weight,std=.01);nn.init.zeros_(self.net[-1].bias)

    def forward(self,obs,parameters):
        n=len(obs);mask=torch.eye(4,device=obs.device)
        params=parameters[:,None,:]*mask[None]
        x=torch.cat((obs[:,None,:].expand(-1,4,-1),params),-1).flatten(0,1)
        q=self.net(x).reshape(n,4,4)
        return q.diagonal(dim1=1,dim2=2)


class Agent:
    def __init__(self,width,device,cfg):
        self.q=MultiPassQ(width).to(device);self.actor=nn.Sequential(mlp(width,4),nn.Tanh()).to(device)
        nn.init.normal_(self.actor[0][-1].weight,std=.01);nn.init.zeros_(self.actor[0][-1].bias)
        self.q_target=copy.deepcopy(self.q).requires_grad_(False)
        self.actor_target=copy.deepcopy(self.actor).requires_grad_(False)
        self.qopt=torch.optim.Adam(self.q.parameters(),lr=cfg['critic_lr'])
        self.aopt=torch.optim.Adam(self.actor.parameters(),lr=cfg['actor_lr'])
        self.updates=0;self.tau=cfg['target_tau']

    @torch.no_grad()
    def act(self,obs,epsilon=0.,noise=0.):
        params=self.actor(obs)
        if noise:params=(params+noise*torch.randn_like(params)).clamp(-1,1)
        skills=self.q(obs,params).argmax(-1)
        if epsilon:
            random=torch.rand(len(obs),device=obs.device)<epsilon
            skills=torch.where(random,torch.randint(4,(len(obs),),device=obs.device),skills)
        return skills,params

    def update(self,batch):
        obs,skill,param,reward,next_obs,discount,done=batch
        with torch.no_grad():
            p=self.actor_target(next_obs)
            chosen=self.q(next_obs,p).argmax(-1)
            bootstrap=self.q_target(next_obs,p).gather(1,chosen[:,None]).squeeze(1)
            target=smdp_target(reward,discount,done,bootstrap)
        predicted=self.q(obs,param).gather(1,skill[:,None]).squeeze(1)
        loss=nn.functional.smooth_l1_loss(predicted,target)
        self.qopt.zero_grad();loss.backward();qn=nn.utils.clip_grad_norm_(self.q.parameters(),10.);self.qopt.step()
        self.q.requires_grad_(False)
        actor_loss=-self.q(obs,self.actor(obs)).mean()
        self.aopt.zero_grad();actor_loss.backward();an=nn.utils.clip_grad_norm_(self.actor.parameters(),5.);self.aopt.step()
        self.q.requires_grad_(True)
        with torch.no_grad():
            for online,target_net in ((self.q,self.q_target),(self.actor,self.actor_target)):
                for p,t in zip(online.parameters(),target_net.parameters()):t.lerp_(p,self.tau)
        self.updates+=1
        return dict(q_loss=float(loss),actor_loss=float(actor_loss),q=float(predicted.mean()),
            target=float(target.mean()),q_grad_norm=float(qn),actor_grad_norm=float(an))

    def state_dict(self):
        return {k:getattr(self,k).state_dict() for k in ('q','actor','q_target','actor_target','qopt','aopt')}|{'updates':self.updates}

    def load_state_dict(self,s):
        for k in ('q','actor','q_target','actor_target','qopt','aopt'):getattr(self,k).load_state_dict(s[k])
        self.updates=s['updates']


class Replay:
    def __init__(self,capacity,width,device):
        self.capacity=capacity;self.count=self.cursor=0
        self.obs=torch.empty(capacity,width,device=device);self.next_obs=torch.empty_like(self.obs)
        self.skill=torch.empty(capacity,dtype=torch.long,device=device)
        self.param=torch.empty(capacity,4,device=device)
        self.reward=torch.empty(capacity,device=device);self.discount=torch.empty_like(self.reward)
        self.done=torch.empty(capacity,dtype=torch.bool,device=device)

    @torch.no_grad()
    def add(self,obs,skill,param,reward,next_obs,discount,done):
        n=len(obs)
        if n>self.capacity:raise ValueError('Insertion exceeds replay capacity')
        ix=(torch.arange(n,device=obs.device)+self.cursor)%self.capacity
        for k,v in zip(('obs','skill','param','reward','next_obs','discount','done'),(obs,skill,param,reward,next_obs,discount,done)):getattr(self,k)[ix]=v
        self.cursor=(self.cursor+n)%self.capacity;self.count=min(self.capacity,self.count+n)

    def sample(self,n):
        ix=torch.randint(self.count,(n,),device=self.obs.device)
        return tuple(getattr(self,k)[ix] for k in ('obs','skill','param','reward','next_obs','discount','done'))
