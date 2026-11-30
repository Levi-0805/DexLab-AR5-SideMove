"""Robot-only Torque reference; original event-driven stage transitions stay in env.
Never writes physics, age, opening flags or success conditions. Search parameters
are development inputs. Closed-loop no-reset qualification is required separately.
"""
import torch

def rotation(rv):
 t=rv.norm(dim=-1).clamp_min(1e-8);v=rv/t[:,None];K=torch.zeros(len(rv),3,3,device=rv.device)
 K[:,0,1]=-v[:,2];K[:,0,2]=v[:,1];K[:,1,0]=v[:,2];K[:,1,2]=-v[:,0];K[:,2,0]=-v[:,1];K[:,2,1]=v[:,0]
 return torch.eye(3,device=rv.device)[None]+t.sin()[:,None,None]*K+(1-t.cos())[:,None,None]*(K@K)
def rotvec(R):
 a=(((R.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)).acos();v=torch.stack((R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]),-1)
 return v*torch.where(a<1e-4,torch.full_like(a,.5),a/(2*a.sin().clamp_min(1e-7)))[:,None]
def smooth(t):
 t=t.clamp(0,1);return t*t*(3-2*t)
class TorqueReference:
 def __init__(self,env,original,opener,insert,lift=None,carrier=None):
  self.e=env;self.original=original;self.carrier=carrier.to(env.device)if carrier is not None else None;self.op=opener.to(env.device);self.ins=insert.to(env.device);self.lp=lift.to(env.device)if lift is not None else None;n=env.num_envs;d=env.device
  self.mode=torch.zeros(n,dtype=torch.long,device=d);self.t=torch.zeros(n,device=d);self.anchor=torch.zeros(n,26,device=d);self.release=self.anchor.clone();self.goal=self.anchor.clone();self.local=torch.zeros(n,3,device=d);self.safe=self.local.clone();self.R=torch.zeros(n,3,3,device=d);self.rv=self.local.clone();self.close=self.anchor.clone();self.up=self.anchor.clone();self.records=[]
  for k,sl in enumerate([slice(0,7),slice(13,20)]):
   kin=env.base.arms[k];kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01;kin.upper[4]=-1.
 @torch.no_grad()
 def act(self,obs,factor,deterministic=False):
  e=self.e;allowed=getattr(e,'reference_alive',torch.ones(e.num_envs,dtype=torch.bool,device=e.device));safe_obs=obs.clone();safe_obs[~allowed]=0;out=list(self.original.act(safe_obs,factor,deterministic=True));s=e.state();stage=e.stage
  new=(allowed&(stage==1)&(self.mode==0)).nonzero().flatten()
  if len(new):
   self.mode[new]=1;self.t[new]=0;self.anchor[new]=e.base.targets[new];self.release[new]=self.anchor[new];self.goal[new]=self.anchor[new];B=s['R'][new];p=self.op
   for side in [0,1]:
    off=side*13;sl=slice(off,off+7);kin=e.base.arms[side];q=self.anchor[new,sl];T,_=kin.fk_jac(q);v1=p[:3]if side==0 else p[6:9];v2=p[3:6]if side==0 else p[6:9];RR=B@rotation(p[9+side*3:12+side*3][None])@B.transpose(1,2)@T[:,:3,:3]
    q1,_=kin.solve(q,T[:,:3,3]+(B@v1[:,None]).squeeze(-1),T[:,:3,:3]if side==0 else RR,iterations=80);q2,_=kin.solve(q1,T[:,:3,3]+(B@v2[:,None]).squeeze(-1),RR,iterations=100)
    self.release[new,sl]=q1;self.goal[new,sl]=q2;self.goal[new,off+7:off+13]=self.anchor[new,off+7:off+13]+p[15+side*6:21+side*6]
  opened=(allowed&(stage==1)&(self.mode==1)&e.opened).nonzero().flatten()
  if len(opened):
   i=opened;self.mode[i]=2;self.t[i]=0;self.anchor[i]=e.base.targets[i];self.goal[i]=self.anchor[i];p=self.ins;self.goal[i,9:13]=p[6:10];rk=e.base.arms[1];T,_=rk.fk_jac(self.anchor[i,13:20]);goal=T[:,:3,3].clone();goal[:,2]=e.initial_right_z[i]-p[10];self.goal[i,13:20],_=rk.solve(self.anchor[i,13:20],goal,T[:,:3,:3],iterations=100)
   if self.carrier is not None:
    c=self.carrier;B=s['R'][i];RT,_=rk.fk_jac(self.anchor[i,13:20]);goal=RT[:,:3,3]-B[:,:,1]*c[0];goal[:,2]=e.initial_right_z[i]-c[1];RR=B@rotation(c[2:5][None])@B.transpose(1,2)@RT[:,:3,:3];self.goal[i,13:20],_=rk.solve(self.anchor[i,13:20],goal,RR,iterations=120);self.goal[i,22:26]=self.anchor[i,22:26]+c[5:9]
   T,_=e.base.arms[0].fk_jac(self.anchor[i,:7]);B=s['R'][i];self.local[i]=(B.transpose(1,2)@(T[:,:3,3]-s['pos'][i])[:,:,None]).squeeze(-1);self.safe[i]=self.local[i];self.safe[i,2]=self.safe[i,2].clamp_min(.125);self.R[i]=B.transpose(1,2)@T[:,:3,:3];hook=torch.diag(torch.tensor([-1.,1.,-1.],device=e.device));final=rotation(p[3:6][None])@hook;self.rv[i]=rotvec(self.R[i].transpose(1,2)@final)
  ii=(allowed&(stage==1)&(self.mode==1)).nonzero().flatten()
  if len(ii):
   t=self.t[ii];cmd=torch.where((t<60)[:,None],torch.lerp(self.anchor[ii],self.release[ii],smooth(t/60)[:,None]),torch.lerp(self.release[ii],self.goal[ii],smooth((t-60)/100)[:,None]));out[0][ii]=cmd/e.scale[stage[ii]]
  ii=(allowed&(stage==1)&(self.mode==2)).nonzero().flatten()
  if len(ii):
   t=self.t[ii];p=self.ins;B=s['R'][ii];outside=torch.lerp(self.local[ii],self.safe[ii],smooth(t/30)[:,None]);local=torch.lerp(outside,p[:3][None],smooth((t-65)/100)[:,None]);goal=s['pos'][ii]+(B@local[:,:,None]).squeeze(-1);RR=B@self.R[ii]@rotation(self.rv[ii]*smooth((t-20)/45)[:,None]);q,_=e.base.arms[0].solve(self.goal[ii,:7],goal,RR,iterations=5);self.goal[ii,:7]=q;cmd=torch.lerp(self.anchor[ii],self.goal[ii],smooth(t/80)[:,None]);cmd[:,:7]=q;cmd[:,9:13]=torch.lerp(self.anchor[ii,9:13],p[6:10][None],smooth((t-95)/80)[:,None]);out[0][ii]=cmd/e.scale[stage[ii]]
  if self.lp is not None:
   ii=(allowed&(stage>=2)&(self.mode<3)).nonzero().flatten()
   if len(ii):
    self.mode[ii]=3;self.t[ii]=0;self.anchor[ii]=e.base.targets[ii];self.close[ii]=self.anchor[ii];self.up[ii]=self.anchor[ii];B=s['R'][ii];p=self.lp
    for side in [0,1]:
     off=side*13;sl=slice(off,off+7);kin=e.base.arms[side];q=self.anchor[ii,sl];T,_=kin.fk_jac(q);goal=T[:,:3,3]+(B@p[side*12:side*12+3,None]).squeeze(-1);RR=B@rotation(p[side*12+3:side*12+6][None])@B.transpose(1,2)@T[:,:3,:3];qc,_=kin.solve(q,goal,RR,iterations=80);up=goal.clone();up[:,2]+=p[24];qu,_=kin.solve(qc,up,RR,iterations=100);self.close[ii,sl]=qc;self.up[ii,sl]=qu;self.close[ii,off+7:off+13]=self.anchor[ii,off+7:off+13]+p[side*12+6:side*12+12];self.up[ii,off+7:off+13]=self.close[ii,off+7:off+13]
   ii=(allowed&(stage>=2)).nonzero().flatten()
   if len(ii):
    t=self.t[ii];cmd=torch.where((t<50)[:,None],torch.lerp(self.anchor[ii],self.close[ii],smooth(t/50)[:,None]),torch.lerp(self.close[ii],self.up[ii],smooth((t-50)/120)[:,None]));out[0][ii]=cmd/e.scale[stage[ii]]
  selected=allowed&(stage>=1);self.t[selected]+=1;self.records.append((obs.cpu().clone(),out[0].cpu().clone(),selected.cpu().clone()))
  return tuple(out)
