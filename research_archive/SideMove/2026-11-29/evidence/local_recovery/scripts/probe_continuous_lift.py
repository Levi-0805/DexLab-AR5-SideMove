"""Physical feasibility: real Insert endpoint -> continuous Lift -> original Hold.

Only robot joint targets are commanded after the initial reset. No object aid.
"""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--per-group',type=int,default=32)
p.add_argument('--wide-grip',action='store_true')
p.add_argument('--force-balance',action='store_true')
p.add_argument('--thumb-grid',action='store_true')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True);app=AppLauncher(a)
try:
 import torch,numpy as np
 from ar5.tasks.side_move.joint.runner import load_banks,setup_environment
 from ar5.tasks.side_move.joint.bootstrap import guards
 from ar5.tasks.side_move.joint.state import capture
 torch.set_num_threads(4)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path'])
 groups=17 if a.thumb_grid else 32 if a.wide_grip or a.force_balance else 16
 n=groups*a.per_group;env,payload,_=setup_environment(cfg,payload,n,a.device)
 assert env.base.robot.joint_names==ck['manifest']['robot_joint_names']
 count=int(ck['bank']['policy_count'][2]);ix=torch.linspace(0,count-1,a.per_group).long().repeat(groups);starts=ck['bank']['policy'][2,ix]
 ids=torch.arange(n,device=env.device);group=ids//a.per_group;env.restore(starts,ids,torch.full_like(ids,2));_,attempted=guards(env)
 anchor=env.base.targets.clone();close=anchor.clone();lifted=anchor.clone()
 if a.thumb_grid:
  close_mm=torch.full((n,),10.,device=env.device);right_distance=torch.zeros(n,device=env.device);rise_m=torch.full((n,),.12,device=env.device)
  values=torch.tensor([.3,.5,.7,.9],device=env.device);index=(group-1).clamp_min(0)
  for qtarget in (close,lifted):
   qtarget[group>0,7]=.02;qtarget[group>0,20]=.02
   qtarget[group>0,8]=values[index[group>0]//4]
   qtarget[group>0,21]=values[index[group>0]%4]
 elif a.force_balance:
  close_mm=(group//8).float()*5.;right_distance=torch.tensor([-10.,-5.,0.,5.],device=env.device)[(group//2)%4]
  rise_m=torch.full((n,),.12,device=env.device);finger_delta=(group%2).float()*.15
  for sl in (slice(9,13),slice(22,26)):close[:,sl]=anchor[:,sl]+finger_delta[:,None];lifted[:,sl]=close[:,sl]
 elif a.wide_grip:
  close_mm=torch.tensor([30.,45.,60.,75.],device=env.device)[group//8]
  rise_m=torch.full((n,),.12,device=env.device)
  roll_delta=torch.tensor([-.2,0.,.2,.4],device=env.device)[(group//2)%4]
  relax=torch.tensor([.5,1.],device=env.device)[group%2]
  close[:,9:13]=anchor[:,9:13]*relax[:,None];lifted[:,9:13]=close[:,9:13]
 else:close_mm=(group//4).float()*5.;rise_m=torch.tensor([.04,.06,.09,.12],device=env.device)[group%4]
 state=env.state();errors=[]
 for side,sign in [(0,-1.),(1,1.)]:
  sl=slice(side*13,side*13+7);kin=env.base.arms[side];q=anchor[:,sl]
  if a.wide_grip or a.force_balance or a.thumb_grid:
   kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01
  if side==0:kin.upper[4]=-1.
  elif a.wide_grip or a.force_balance or a.thumb_grid:kin.lower[4]=1.
  T,_=kin.fk_jac(q)
  distance=(close_mm if side==0 else right_distance) if a.force_balance or a.thumb_grid else close_mm if side==0 or not a.wide_grip else torch.full_like(close_mm,10.)
  goal=T[:,:3,3]+sign*distance[:,None]/1000*state['R'][:,:,1]
  rotation=T[:,:3,:3]
  if a.wide_grip and side==0:
   rx=torch.eye(3,device=env.device).repeat(n,1,1);c=roll_delta.cos();sn=roll_delta.sin();rx[:,1,1]=c;rx[:,2,2]=c;rx[:,1,2]=-sn;rx[:,2,1]=sn
   rotation=state['R']@rx@state['R'].transpose(1,2)@rotation
  qc,_=kin.solve(q,goal,rotation,iterations=100)
  ql,_=kin.solve(qc,goal+torch.stack((torch.zeros_like(rise_m),torch.zeros_like(rise_m),rise_m),-1),rotation,iterations=140)
  close[:,sl]=qc;lifted[:,sl]=ql
  actual,_=kin.fk_jac(ql);errors.append((actual[:,:3,3]-(goal+torch.stack((torch.zeros_like(rise_m),torch.zeros_like(rise_m),rise_m),-1))).norm(dim=-1))
 active=torch.ones(n,dtype=torch.bool,device=env.device);lift_wins=torch.zeros_like(active);hold_wins=torch.zeros_like(active);records={};lift_states=[];hold_states=[];began=time.time()
 def smooth(x):return x*x*(3-2*x)
 with torch.no_grad():
  for step in range(600):
   target=torch.lerp(anchor,close,smooth(min(1.,step/40.))) if step<40 else torch.lerp(close,lifted,smooth(min(1.,(step-40)/100.)))
   old=env.stage.clone();_,success,failed,timeout,info=env.advance(target/env.scale[env.stage]);s=info['state']
   for k,v in dict(alive=active,stage=old,success=success,failed=failed,timeout=timeout,dwell=env.base.dwell,clearance=s['clearance'],side=s['side_support_load'],bottom=s['bottom_load'],weight=s['weight'],speed=s['speed'],spin=s['spin'],tilt=s['tilt'],palm=s['palm_load']).items():records.setdefault(k,[]).append(v.cpu().numpy().copy())
   win=active&success&~failed
   new_lift=(win&(old==2)).nonzero().flatten()
   if len(new_lift):
    lift_wins[new_lift]=True;lift_states.append(dict(group=group[new_lift].cpu(),states=capture(env.base,new_lift)))
    before=capture(env.base,new_lift);env.enter(new_lift,torch.full_like(new_lift,3));assert torch.equal(before,capture(env.base,new_lift))
   new_hold=(win&(old==3)).nonzero().flatten()
   if len(new_hold):hold_wins[new_hold]=True;hold_states.append(dict(group=group[new_hold].cpu(),states=capture(env.base,new_hold)))
   active &= ~(failed|timeout|(win&(old==3)))
   if step%50==0:print('CONTINUOUS_PROBE',step,'lift',int(lift_wins.sum()),'hold',int(hold_wins.sum()),'alive',int(active.sum()),'sec',round(time.time()-began,1),flush=True)
   if not active.any():break
 np.savez_compressed(a.output/'trace.npz',**{k:np.stack(v) for k,v in records.items()})
 torch.save(dict(lift_states=lift_states,hold_states=hold_states,anchor=anchor.cpu(),close=close.cpu(),lifted=lifted.cpu(),start_indices=ix,ik_error=torch.stack(errors,-1).cpu(),joint_names=payload['joint_names']),a.output/'physical-states.pt')
 rows=[]
 for i in range(groups):
  row=dict(group=i,inward_mm=10 if a.thumb_grid else (i//8)*5 if a.force_balance else [30,45,60,75][i//8] if a.wide_grip else (i//4)*5,rise_mm=120 if a.wide_grip or a.force_balance or a.thumb_grid else [40,60,90,120][i%4],candidates=a.per_group,lift_successes=int(lift_wins[group==i].sum()),hold_successes=int(hold_wins[group==i].sum()))
  if a.thumb_grid:row.update(thumb_left=None if i==0 else [.3,.5,.7,.9][(i-1)//4],thumb_right=None if i==0 else [.3,.5,.7,.9][(i-1)%4])
  if a.force_balance:row.update(right_inward_mm=[-10,-5,0,5][(i//2)%4],finger_delta_rad=(i%2)*.15)
  if a.wide_grip:row.update(left_roll_delta_rad=[-.2,0,.2,.4][(i//2)%4],left_finger_factor=[.5,1.][i%2])
  rows.append(row)
 result=dict(kind='Robot-commanded physical feasibility, not a trained policy result',object_write_attempts=len(attempted),seconds=time.time()-began,groups=rows)
 (a.output/'result.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
