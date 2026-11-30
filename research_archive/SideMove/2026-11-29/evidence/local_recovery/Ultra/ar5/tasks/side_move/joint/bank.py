"""LHTB reset sampling: immutable seeds, online predecessor rings, difficulty EMAs.

Adapted to complete AR5/B06 states from user-owned LHTB e698aed. Sampling
groups before slots prevents one difficult provenance family taking over.
"""
import torch
from .state import STATE_DIM


class ResetBank:
    def __init__(self,seeds,groups,warmup=200,seed=20261115):
        if seeds.ndim!=3 or seeds.shape[0]!=4 or seeds.shape[-1]!=STATE_DIM:
            raise ValueError('Four equally sized, complete physical seed banks required')
        if groups.shape!=seeds.shape[:2] or not torch.isfinite(seeds).all() or not ((groups==0)|(groups==1)).all():
            raise ValueError('Invalid seed groups or states')
        self.seed=seeds.detach().cpu().contiguous().clone()
        self.groups=groups.detach().cpu().long().clone()
        self.capacity=seeds.shape[1];self.warmup=warmup
        self.policy=torch.zeros_like(self.seed)
        self.policy_count=torch.zeros(4,dtype=torch.long)
        self.policy_total=torch.zeros(4,dtype=torch.long)
        self.version=torch.zeros(4,self.capacity,dtype=torch.long)
        self.stage_success=torch.full((4,),.5)
        self.stage_episodes=torch.zeros(4,dtype=torch.long)
        self.stage_wins=torch.zeros(4,dtype=torch.long)
        self.group_success=torch.full((4,2),.5)
        self.group_episodes=torch.zeros(4,2,dtype=torch.long)
        self.group_wins=torch.zeros(4,2,dtype=torch.long)
        self.mix_fraction=torch.zeros(4)
        self.success=torch.full((2,4,self.capacity),.5)
        self.visits=torch.zeros_like(self.success)
        self.generator=torch.Generator().manual_seed(seed)

    def stage_probs(self):
        if self.stage_episodes.min()<self.warmup:
            return torch.full((4,),.25)
        rate=self.stage_success.clone()
        for k in range(1,4):
            if (self.groups[k]==1).any() and self.group_episodes[k,1]>=64:
                rate[k]=torch.minimum(rate[k],self.group_success[k,1])
        weight=(rate+.1).reciprocal()
        return .1+.6*weight/weight.sum()

    def sample(self,n,fixed_stage=None):
        if fixed_stage is not None and fixed_stage not in range(4):raise ValueError('Stage must be 0..3')
        stage=(torch.multinomial(self.stage_probs(),n,True,generator=self.generator) if fixed_stage is None
               else torch.full((n,),fixed_stage,dtype=torch.long))
        source=torch.zeros(n,dtype=torch.long);index=torch.zeros_like(source);group=torch.zeros_like(source)
        states=torch.empty(n,STATE_DIM)
        for k in range(4):
            ids=(stage==k).nonzero().flatten()
            if not len(ids):continue
            if self.policy_count[k]:
                source[ids]=(torch.rand(len(ids),generator=self.generator)<self.mix_fraction[k]).long()
            for src in range(2):
                selected=ids[source[ids]==src]
                if not len(selected):continue
                if src:
                    families=torch.ones(len(selected),dtype=torch.long)
                else:
                    present=self.groups[k].unique()
                    families=present[torch.randint(len(present),(len(selected),),generator=self.generator)]
                for family in families.unique():
                    sub=selected[families==family]
                    eligible=(self.groups[k]==family).nonzero().flatten() if not src else torch.arange(int(self.policy_count[k]))
                    weight=(self.success[src,k,eligible]+.1).reciprocal()
                    prob=.2/len(eligible)+.8*weight/weight.sum()
                    ix=eligible[torch.multinomial(prob,len(sub),True,generator=self.generator)]
                    # A generation ticket prevents an old episode outcome
                    # updating a ring slot that has since been overwritten.
                    index[sub]=ix if not src else ix+self.version[k,ix]*self.capacity
                    group[sub]=family
                    states[sub]=(self.seed if not src else self.policy)[k,ix]
        return states,stage,source,index,group

    def _target_mix(self,k):
        if not k or self.stage_wins[k]<32 or self.stage_success[k]<.20:
            return 0.
        if (self.groups[k]==1).any() and (self.group_episodes[k,1]<64 or self.group_success[k,1]<.20):
            return 0.
        competence=min(1.,max(0.,(float(self.stage_success[k])-.2)/.5))
        return min(.8,float(self.policy_total[k])/(float(self.policy_total[k])+1024))*competence

    def record(self,stages,sources,indices,success,groups):
        stages,sources,indices,success,groups=[v.detach().cpu() for v in (stages,sources,indices,success,groups)]
        for k in range(4):
            selected=(stages==k)&(sources!=-2);n=int(selected.sum())
            if not n:continue
            self.stage_success[k].lerp_(success[selected].float().mean(),1-.99**n)
            self.stage_episodes[k]+=n;self.stage_wins[k]+=int(success[selected].sum())
            for group in (0,1):
                part=selected&(groups==group);count=int(part.sum())
                if count:
                    self.group_success[k,group].lerp_(success[part].float().mean(),1-.99**count)
                    self.group_episodes[k,group]+=count;self.group_wins[k,group]+=int(success[part].sum())
            target=self._target_mix(k);old=float(self.mix_fraction[k])
            self.mix_fraction[k]=min(target,old+.001*n) if target>old else max(target,old-.01*n)
        slots=indices.remainder(self.capacity)
        current=(indices//self.capacity)==self.version[stages,slots]
        valid=(sources>=0)&((sources==0)|current)
        if not valid.any():return
        key=sources[valid]*4*self.capacity+stages[valid]*self.capacity+slots[valid]
        unique,inverse=key.unique(return_inverse=True)
        hits=torch.bincount(inverse,minlength=len(unique)).float()
        wins=torch.zeros_like(hits).scatter_add_(0,inverse,success[valid].float())
        rate=self.success.view(-1);visits=self.visits.view(-1);decay=.95**hits
        rate[unique]=rate[unique]*decay+(wins/hits)*(1-decay);visits[unique]+=hits

    def insert(self,destination,states):
        if destination not in (1,2,3):
            raise ValueError('Only qualified predecessor terminals seed successors')
        if not len(states):return
        states=states.detach().cpu()
        if states.shape[-1]!=STATE_DIM or not torch.isfinite(states).all():
            raise ValueError('Invalid physical predecessor state')
        count=len(states);tail=states[-self.capacity:]
        start=int(self.policy_total[destination])+count-len(tail)
        ix=(torch.arange(len(tail))+start)%self.capacity
        self.policy[destination,ix]=tail
        self.version[destination,ix]=(torch.arange(len(tail))+start)//self.capacity+1
        self.success[1,destination,ix]=.5;self.visits[1,destination,ix]=0
        self.policy_total[destination]+=count
        self.policy_count[destination]=min(self.capacity,int(self.policy_total[destination]))

    def state_dict(self):
        return {**{k:v for k,v in vars(self).items() if isinstance(v,(torch.Tensor,int))},
                'generator_state':self.generator.get_state()}

    def load_state_dict(self,state):
        for k,v in state.items():
            if k=='generator_state':self.generator.set_state(v.cpu())
            else:setattr(self,k,v.cpu() if torch.is_tensor(v) else v)

    def stats(self):
        return dict(reset_probability=self.stage_probs().tolist(),success_ema=self.stage_success.tolist(),
            episodes=self.stage_episodes.tolist(),wins=self.stage_wins.tolist(),
            group_success_ema=self.group_success.tolist(),group_episodes=self.group_episodes.tolist(),
            policy_count=self.policy_count.tolist(),policy_total=self.policy_total.tolist(),
            policy_mix=self.mix_fraction.tolist())
