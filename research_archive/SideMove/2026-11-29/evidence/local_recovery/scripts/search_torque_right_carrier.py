"""Isolate genuine Right-finger/table carriage without wrist/arm assistance.
This is a PARTIAL physical subgoal, not a full Insert or task success. Keep
original phase age/history and all original physics. Left remains outside.
"""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--opening-bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--candidates',type=int,default=48);p.add_argument('--cases',type=int,default=8);p.add_argument('--iterations',type=int,default=12);p.add_argument('--seed',type=int,default=271135)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.stage1_probe.scene import ARM_BODIES
 torch.set_num_threads(4);torch.manual_seed(a.seed);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);n=a.candidates*a.cases;env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));ids=torch.arange(n,device=env.device);case=ids%a.cases;data=torch.load(a.opening_bank,map_location='cpu',weights_only=False);assert data['object_write_attempts']==0 and data['natural_open_consecutive_ticks']==1;states=data['states'];ages=data['age'];history=data['history'];assert len(states)==a.cases
 mean=torch.tensor([.020,.035]+[0.]*3+[.10]*4,device=env.device);std=torch.tensor([.012,.010]+[.12]*3+[.15]*4,device=env.device);low=torch.tensor([0.,.016]+[-.35]*3+[-.30]*4,device=env.device);high=torch.tensor([.060,.075]+[.35]*3+[.50]*4,device=env.device);minimum=torch.tensor([.002,.002]+[.025]*3+[.035]*4,device=env.device);original=None;results=[];best=-float('inf');began=time.time()
 def rotation(rv):
  theta=rv.norm(dim=-1).clamp_min(1e-8);axis=rv/theta[:,None];K=torch.zeros(len(rv),3,3,device=env.device);K[:,0,1]=-axis[:,2];K[:,0,2]=axis[:,1];K[:,1,0]=axis[:,2];K[:,1,2]=-axis[:,0];K[:,2,0]=-axis[:,1];K[:,2,1]=axis[:,0]
  return torch.eye(3,device=env.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
 def smooth(x):return x*x*(3-2*x)
 with torch.no_grad():
  for iteration in range(a.iterations):
   if original is not None:unguard(env,original)
   params=(mean+std*torch.randn(a.candidates,9,device=env.device)).clamp(low,high);params[0]=mean;pars=params[ids//a.cases];env.restore(states[case.cpu()],ids,torch.ones_like(ids))
   for name,value in history.items():getattr(env,name).copy_(value[case.cpu()].to(env.device))
   env.base.age.copy_(ages[case.cpu()].to(env.device));env.opened.fill_(True);original,attempted=guards(env);anchor=env.base.targets.clone();s=env.state();B=s['R'];lift=anchor.clone();upright=anchor.clone();right=anchor.clone()
   lk,rk=env.base.arms
   for kin,sl in [(lk,slice(0,7)),(rk,slice(13,20))]:kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01;kin.upper[4]=-1.
   LT,_=lk.fk_jac(anchor[:,:7]);local=(B.transpose(1,2)@(LT[:,:3,3]-s['pos'])[:,:,None]).squeeze(-1);local[:,2]=local[:,2].clamp_min(.125);left_goal=s['pos']+(B@local[:,:,None]).squeeze(-1);ql,_=lk.solve(anchor[:,:7],left_goal,LT[:,:3,:3],iterations=100);hook=torch.diag(torch.tensor([-1.,1.,-1.],device=env.device));yaw=rotation(torch.tensor([[0.,0.,-.25]],device=env.device)).expand(n,-1,-1);qu,_=lk.solve(ql,left_goal,B@yaw@hook,iterations=160);lift[:,:7]=ql;upright[:,:7]=qu
   RT,_=rk.fk_jac(anchor[:,13:20]);right_goal=RT[:,:3,3]-B[:,:,1]*pars[:,0,None];right_goal[:,2]=env.initial_right_z-pars[:,1];right_R=B@rotation(pars[:,2:5])@B.transpose(1,2)@RT[:,:3,:3];qr,right_error=rk.solve(anchor[:,13:20],right_goal,right_R,iterations=160);right[:,13:20]=qr;right[:,22:26]=anchor[:,22:26]+pars[:,5:9]
   active=torch.ones(n,dtype=torch.bool,device=env.device);wins=torch.zeros_like(active);full_insert=wins.clone();dwell=torch.zeros(n,dtype=torch.long,device=env.device);maximum=dwell.clone();dense=torch.zeros(n,device=env.device);samples=dense.clone();peak=dense.clone();frozen=anchor.clone();snapshots=[];insert_snapshots=[];frames=[]
   for step in range(270):
    was_alive=active.clone();u_lift=smooth(min(1.,step/30.));u_rotate=smooth(max(0.,min(1.,(step-30)/60.)));u_right=smooth(max(0.,min(1.,(step-20)/100.)));u_hand=smooth(min(1.,step/40.));command=anchor.clone();command[:,:7]=torch.lerp(anchor[:,:7],lift[:,:7],u_lift)if step<30 else torch.lerp(lift[:,:7],upright[:,:7],u_rotate);command[:,13:20]=torch.lerp(anchor[:,13:20],right[:,13:20],u_right);command[:,22:26]=torch.lerp(anchor[:,22:26],right[:,22:26],u_hand);command[~active]=frozen[~active];_,success,failed,timeout,info=env.advance(command/env.scale[env.stage]);s=info['state'];w=s['weight']
    carrier=(s['bottom_load'][:,1]>.10*w)&(s['finger_count'][:,1]>=1)&(s['support_x'][:,1].abs()<.10)&(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)&(s['platform_load']>.10*w)&(s['left_gap']>.020)&(s['left_gap']<.065)&(s['right_down']>.015)&(s['right_down']<.085)&(s['roll']>.04)&(s['tilt']<.23)&(s['com_edge']>.004)&(s['com_edge']<.12)&(s['speed']<.08)&(s['spin']<.5)&(s['x_error'].abs()<.045)&(s['yaw'].abs()<.18)&(s['bottom_load'][:,0]<.03*w)&(s['left_up_force']<.10*w)
    dwell=torch.where(active&carrier&~failed,dwell+1,0);maximum=torch.maximum(maximum,dwell);new=active&(dwell>=25)&(env.base.age<=270)&~failed;wins|=new
    if new.any():
     ix=new.nonzero().flatten();snapshots.append(dict(indices=ix.cpu(),states=capture(env.base,ix),age=env.base.age[ix].cpu(),history={name:getattr(env,name)[ix].cpu()for name in history}))
    genuine=active&success&~failed;full_insert|=genuine
    if genuine.any():ix=genuine.nonzero().flatten();insert_snapshots.append(dict(indices=ix.cpu(),states=capture(env.base,ix)))
    under=(s['bottom_load'][:,1]/(.20*w)).clamp(0,1);table=(s['platform_load']/(.15*w)).clamp(0,1);safe=torch.exp(-s['body_force']/2-s['arm_table_force']/2-s['hand_table_force'].sum(-1)/3);pose=torch.exp(-(s['tilt']/.23).square()-(s['x_error']/.05).square()-(s['yaw']/.2).square());stable=torch.exp(-s['speed']/.08-s['spin']/.5);gap=(1-(s['left_gap']-.04).abs()/.035).clamp(0,1);quality=torch.nan_to_num(under*table*safe*pose*stable*gap,nan=0.,posinf=0.,neginf=0.);valid=active&~failed;peak=torch.maximum(peak,torch.where(valid,quality,0.))
    if step>=120:dense+=torch.where(valid,quality,0.);samples+=active
    retired=active&(new|failed|timeout|genuine|(env.base.age>=270))
    if retired.any():frozen[retired]=torch.nan_to_num(env.base.robot.data.joint_pos[retired][:,env.base.ids],nan=0.,posinf=0.,neginf=0.).clamp(env.base.limits[:,0],env.base.limits[:,1])
    active&=~retired
    if step%40==0:frames.append(dict(step=step,states=capture(env.base,ids),alive=was_alive.cpu(),carrier=carrier.cpu(),bottom=s['bottom_load'].cpu(),weight=w.cpu(),body=s['body_force'].cpu(),body_by_arm=torch.stack([env.base.scene['box_contact'].data.force_matrix_w[:,0,[34+i for i,name in enumerate(ARM_BODIES)if name.startswith(side+'_')]].norm(dim=-1).sum(-1)for side in ['L','R']],-1).cpu(),hand_table=s['hand_table_force'].cpu(),left_gap=s['left_gap'].cpu(),right_down=s['right_down'].cpu(),dwell=dwell.cpu()))
    if step%80==0:print('RIGHT_CARRIER',iteration,step,'partial_wins',int(wins.sum()),'full_Insert',int(full_insert.sum()),'alive',int(active.sum()),flush=True)
    if not active.any():break
   individual=30*wins.float()+30*full_insert.float()+4*dense/samples.clamp_min(1)+peak+.5*(maximum.float()/25).clamp_max(1);score=individual.reshape(a.candidates,a.cases).mean(-1);elite=score.topk(max(6,a.candidates//8)).indices;winner=int(score.argmax());value=float(score[winner]);mean=.25*mean+.75*params[elite].mean(0);std=(.3*std+.7*params[elite].std(0,unbiased=False)).clamp_min(minimum);row=dict(iteration=iteration,best_score=value,partial_carrier_wins=int(wins.reshape(a.candidates,a.cases)[winner].sum()),cases=a.cases,candidates=a.candidates,total_partial_wins=int(wins.sum()),original_full_Insert_wins=int(full_insert.sum()),seconds=time.time()-began,object_write_attempts=len(attempted),not_a_full_task_result=True);results.append(row);torch.save(dict(params=params.cpu(),scores=score.cpu(),wins=wins.cpu(),partial_carrier_states=snapshots,full_Insert_states=insert_snapshots,frames=frames,mean=mean.cpu(),std=std.cpu(),source_open_states=states,source_history=history,source_ages=ages,anchor=anchor.cpu(),left_lift=lift.cpu(),left_upright=upright.cpu(),right_goal=right.cpu(),right_ik_error=right_error.cpu()),a.output/f'iteration-{iteration}.pt')
   if value>best:best=value;torch.save(dict(params=params[winner].cpu(),score=value,iteration=iteration,result=row),a.output/'best.pt')
   (a.output/'results.json').write_text(json.dumps(results,indent=2));print('RIGHT_CARRIER_CEM_RESULT',json.dumps(row),flush=True)
   if(a.output/'STOP').exists():break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
