"""No-reset original full-chain test of a searched robot-only motion reference.
This is a physical diagnostic/teacher, explicitly NOT a trained PPO result.
"""
import argparse,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--parameters',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256);p.add_argument('--seed',type=int,default=20461116)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);app=AppLauncher(a)
try:
 import torch,numpy as np
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor import evaluate
 torch.set_num_threads(4);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 original=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);original.load_state_dict(ck['model']);pars=torch.load(a.parameters,map_location=env.device,weights_only=False)['params'];n=env.num_envs
 class Reference:
  def __init__(self):
   self.anchor=torch.zeros(n,26,device=env.device);self.close=self.anchor.clone();self.lifted=self.anchor.clone();self.initialized=torch.zeros(n,dtype=torch.bool,device=env.device);self.ticks=torch.zeros(n,device=env.device);self.records=[]
  @torch.no_grad()
  def act(self,obs,factor,deterministic=False):
   result=list(original.act(obs,factor,deterministic=True));selected=env.stage>=2;new=selected&~self.initialized;ids=new.nonzero().flatten()
   if len(ids):
    self.initialized[ids]=True;self.ticks[ids]=0.;self.anchor[ids]=env.base.targets[ids];self.close[ids]=self.anchor[ids];self.lifted[ids]=self.anchor[ids];s=env.state();B=s['R'][ids]
    for side in (0,1):
     off=side*13;sl=slice(off,off+7);kin=env.base.arms[side];q=self.anchor[ids,sl];kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01
     if side==0:kin.upper[4]=-1.
     else:kin.lower[4]=1.
     T,_=kin.fk_jac(q);rv=pars[side*12+3:side*12+6];theta=rv.norm().clamp_min(1e-8);axis=rv/theta;K=torch.zeros(3,3,device=env.device);K[0,1]=-axis[2];K[0,2]=axis[1];K[1,0]=axis[2];K[1,2]=-axis[0];K[2,0]=-axis[1];K[2,1]=axis[0]
     rot=torch.eye(3,device=env.device)+theta.sin()*K+(1-theta.cos())*(K@K);goal=T[:,:3,3]+(B@pars[side*12:side*12+3,None]).squeeze(-1);rotation=B@rot@B.transpose(1,2)@T[:,:3,:3]
     qc,_=kin.solve(q,goal,rotation,iterations=80);up=torch.zeros_like(goal);up[:,2]=pars[24];ql,_=kin.solve(qc,goal+up,rotation,iterations=100);self.close[ids,sl]=qc;self.lifted[ids,sl]=ql
     self.close[ids,off+7:off+13]=self.anchor[ids,off+7:off+13]+pars[side*12+6:side*12+12];self.lifted[ids,off+7:off+13]=self.close[ids,off+7:off+13]
   t=self.ticks;u=(t/50).clamp(0,1);v=((t-50)/120).clamp(0,1);u=u*u*(3-2*u);v=v*v*(3-2*v);target=torch.where((t<50)[:,None],torch.lerp(self.anchor,self.close,u[:,None]),torch.lerp(self.close,self.lifted,v[:,None]));result[0][selected]=target[selected]/env.scale[env.stage[selected]];self.ticks[selected]+=1
   self.records.append((obs.cpu().clone(),result[0].cpu().clone(),selected.cpu().clone()))
   return tuple(result)
 reference=Reference();report,_=evaluate(env,reference,payload,a.seed,chain=True,output=a.output/'diagnostics');report.update(solution_type='Searched robot-only motion reference; not a trained PPO policy',parameters=str(a.parameters));(a.output/'result.json').write_text(json.dumps(report,indent=2));print('REFERENCE_FULL_CHAIN',json.dumps(report),flush=True)
 trace=np.load(a.output/'diagnostics/trace.npz');wins=np.any(trace['alive']&trace['success']&~trace['failed']&(trace['stage']==3),axis=0);winning=torch.tensor(wins)
 records=reference.records;observations=torch.stack([r[0] for r in records]);actions=torch.stack([r[1]for r in records]);mask=torch.stack([r[2]for r in records])&winning[None]&torch.from_numpy(trace['alive']);torch.save(dict(obs=observations[mask],action=actions[mask],source_env_id=torch.arange(n)[None].expand(mask.shape)[mask],winning_envs=winning,report=report),a.output/'successful-demonstrations.pt');print('DEMONSTRATIONS',int(mask.sum()),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
