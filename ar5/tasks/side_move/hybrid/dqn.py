"""Discrete Double DQN for direct selection of four frozen BBC policies."""
import copy
import torch
from torch import nn


def q_network(width):
    layers=[]
    for h in (256,256,128):
        layers.extend((nn.Linear(width,h),nn.ELU()));width=h
    layers.append(nn.Linear(width,4))
    nn.init.normal_(layers[-1].weight,std=.01);nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


def smdp_target(reward,discount,done,bootstrap):
    return reward+discount*(~done)*bootstrap


class Agent:
    def __init__(self,width,device,cfg):
        self.q=q_network(width).to(device)
        self.q_target=copy.deepcopy(self.q).requires_grad_(False)
        self.qopt=torch.optim.Adam(self.q.parameters(),lr=cfg['critic_lr'])
        self.updates=0;self.tau=cfg['target_tau']

    @torch.no_grad()
    def act(self,obs,epsilon=0.):
        skills=self.q(obs).argmax(-1)
        if epsilon:
            random=torch.rand(len(obs),device=obs.device)<epsilon
            skills=torch.where(random,torch.randint(4,(len(obs),),device=obs.device),skills)
        return skills

    def update(self,batch):
        obs,skill,reward,next_obs,discount,done=batch
        with torch.no_grad():
            chosen=self.q(next_obs).argmax(-1)
            bootstrap=self.q_target(next_obs).gather(1,chosen[:,None]).squeeze(1)
            target=smdp_target(reward,discount,done,bootstrap)
        predicted=self.q(obs).gather(1,skill[:,None]).squeeze(1)
        loss=nn.functional.smooth_l1_loss(predicted,target)
        self.qopt.zero_grad();loss.backward()
        qn=nn.utils.clip_grad_norm_(self.q.parameters(),10.);self.qopt.step()
        with torch.no_grad():
            for p,t in zip(self.q.parameters(),self.q_target.parameters()):t.lerp_(p,self.tau)
        self.updates+=1
        return dict(q_loss=float(loss),q=float(predicted.mean()),target=float(target.mean()),q_grad_norm=float(qn))

    def state_dict(self):
        return {k:getattr(self,k).state_dict() for k in ('q','q_target','qopt')}|{'updates':self.updates}

    def load_state_dict(self,s):
        for k in ('q','q_target','qopt'):getattr(self,k).load_state_dict(s[k])
        self.updates=s['updates']


class Replay:
    def __init__(self,capacity,width,device):
        self.capacity=capacity;self.count=self.cursor=0
        self.obs=torch.empty(capacity,width,device=device);self.next_obs=torch.empty_like(self.obs)
        self.skill=torch.empty(capacity,dtype=torch.long,device=device)
        self.reward=torch.empty(capacity,device=device);self.discount=torch.empty_like(self.reward)
        self.done=torch.empty(capacity,dtype=torch.bool,device=device)

    @torch.no_grad()
    def add(self,obs,skill,reward,next_obs,discount,done):
        n=len(obs)
        if n>self.capacity:raise ValueError('Insertion exceeds replay capacity')
        ix=(torch.arange(n,device=obs.device)+self.cursor)%self.capacity
        for k,v in zip(('obs','skill','reward','next_obs','discount','done'),(obs,skill,reward,next_obs,discount,done)):
            getattr(self,k)[ix]=v
        self.cursor=(self.cursor+n)%self.capacity;self.count=min(self.capacity,self.count+n)

    def sample(self,n):
        ix=torch.randint(self.count,(n,),device=self.obs.device)
        return tuple(getattr(self,k)[ix] for k in ('obs','skill','reward','next_obs','discount','done'))
