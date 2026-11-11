"""Only interpolate physical joint targets; no object or robot pose writes."""
import torch


def smoothstep(x):
    x=x.clamp(0,1)
    return x*x*x*(10+x*(-15+6*x))


class Transition:
    def __init__(self,n,device,limits):
        self.skill=torch.full((n,),-1,dtype=torch.long,device=device)
        self.q=torch.zeros(n,26,device=device);self.velocity=torch.zeros_like(self.q)
        self.start=self.q.clone();self.start_velocity=self.q.clone()
        self.duration=torch.full((n,),.02,device=device);self.elapsed=torch.zeros_like(self.duration)
        self.switch_age=torch.zeros_like(self.duration);self.limits=limits

    def reset(self,ids,targets):
        self.skill[ids]=-1;self.q[ids]=targets;self.velocity[ids]=0
        self.start[ids]=targets;self.start_velocity[ids]=0
        self.duration[ids]=.02;self.elapsed[ids]=0;self.switch_age[ids]=0

    def select(self,ids,skill,parameter,force=None):
        changed=self.skill[ids]!=skill
        if force is not None:changed|=force
        take=ids[changed]
        self.start[take]=self.q[take]
        # Bound the extrapolated starting tangent; do not impose a global
        # arm velocity filter on a BBC that is already executing normally.
        self.start_velocity[take]=self.velocity[take].clamp(-2,2)
        self.duration[take]=.02+.03*(parameter[changed]+1).clamp(0,2)
        self.elapsed[take]=0;self.switch_age[take]=0
        self.skill[ids]=skill
        return changed

    def step(self,target,dt=.02,hard=False):
        old=self.q.clone();oldv=self.velocity.clone()
        self.elapsed+=dt;self.switch_age+=dt
        w=smoothstep(self.elapsed/self.duration)[:,None]
        q=(1-w)*(self.start+self.start_velocity*self.elapsed[:,None])+w*target
        if hard:q=target
        self.q=q.clamp(self.limits[:,0],self.limits[:,1])
        self.velocity=(self.q-old)/dt
        return self.q,(self.velocity-oldv)/dt
