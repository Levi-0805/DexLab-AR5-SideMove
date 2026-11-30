"""Condition-triggered real opening replay -> box-frame insertion search.
Preserve the actual original Stage1 age/right-height/history across subphase
replay. Only robot joint commands after resets; original15tick Insert gate.
"""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--opener',type=Path,required=True);p.add_argument('--insertion-reference',type=Path,required=True);p.add_argument('--carrier-reference',type=Path,required=True);p.add_argument('--opening-bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--candidates',type=int,default=48);p.add_argument('--cases',type=int,default=8);p.add_argument('--iterations',type=int,default=12);p.add_argument('--seed',type=int,default=271131)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import load_banks
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.stage2_probe import logic as insertion
 from ar5.tasks.side_move.stage1_probe.scene import ARM_BODIES
 torch.set_num_threads(4);torch.manual_seed(a.seed);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path']);n=a.candidates*a.cases;env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));ids=torch.arange(n,device=env.device);case=ids%a.cases
 source_open=torch.load(a.opening_bank,map_location='cpu',weights_only=False);open_states=source_open['states'];ages=source_open['age'];open_history=source_open['history'];assert source_open['object_write_attempts']==0 and source_open['natural_open_consecutive_ticks']==1 and len(open_states)==a.cases
 original=None;began=time.time()
 def rotation(rv):
  theta=rv.norm(dim=-1).clamp_min(1e-8);axis=rv/theta[:,None];K=torch.zeros(len(rv),3,3,device=env.device);K[:,0,1]=-axis[:,2];K[:,0,2]=axis[:,1];K[:,1,0]=axis[:,2];K[:,1,2]=-axis[:,0];K[:,2,0]=-axis[:,1];K[:,2,1]=axis[:,0]
  return torch.eye(3,device=env.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
 def smooth(t):return t*t*(3-2*t)
 def rotation_vector(matrix):
  cosine=((matrix.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1.,1.);angle=cosine.acos();skew=torch.stack((matrix[:,2,1]-matrix[:,1,2],matrix[:,0,2]-matrix[:,2,0],matrix[:,1,0]-matrix[:,0,1]),-1);factor=torch.where(angle<1e-4,torch.full_like(angle,.5),angle/(2*angle.sin().clamp_min(1e-7)));return skew*factor[:,None]

 with torch.no_grad():
  fixed_left=torch.load(a.insertion_reference,map_location=env.device,weights_only=False)['params'];carrier_start=torch.load(a.carrier_reference,map_location=env.device,weights_only=False)['params'];mean=carrier_start.clone();std=torch.tensor([.006,.008]+[.08]*3+[.12]*4,device=env.device);low=torch.tensor([0.,.016]+[-.35]*3+[-.35]*4,device=env.device);high=torch.tensor([.04,.075]+[.35]*3+[.50]*4,device=env.device);minimum=torch.tensor([.0015,.002]+[.02]*3+[.025]*4,device=env.device);results=[];best=-float('inf');best_params=carrier_start.clone()
  for iteration in range(a.iterations):
   
   if original is not None:unguard(env,original)
   params=(mean+std*torch.randn(a.candidates,9,device=env.device)).clamp(low,high);params[0]=best_params;params[1]=0.;params[1,1]=fixed_left[10];right_pars=params[ids//a.cases];pars=fixed_left[None].expand(n,-1);env.restore(open_states[case.cpu()],ids,torch.ones_like(ids))
   for name,value in open_history.items():getattr(env,name).copy_(value[case.cpu()].to(env.device))
   env.base.age.copy_(ages[case.cpu()].to(env.device));env.opened.fill_(True) # replay the genuinely observed opening history, not an invented event
   original,attempted=guards(env);anchor=env.base.targets.clone();target=anchor.clone();target[:,9:13]=pars[:,6:10];right_kin=env.base.arms[1];right_kin.lower=env.base.limits[13:20,0]+.01;right_kin.upper=env.base.limits[13:20,1]-.01;right_kin.upper[4]=-1.;RT,_=right_kin.fk_jac(anchor[:,13:20]);s=env.state();B=s['R'];right_goal=RT[:,:3,3]-B[:,:,1]*right_pars[:,0,None];right_goal[:,2]=env.initial_right_z-right_pars[:,1];right_orientation=B@rotation(right_pars[:,2:5])@B.transpose(1,2)@RT[:,:3,:3];target[:,13:20],right_error=right_kin.solve(anchor[:,13:20],right_goal,right_orientation,iterations=120);target[:,22:26]=anchor[:,22:26]+right_pars[:,5:9];kin=env.base.arms[0];kin.lower=env.base.limits[:7,0]+.01;kin.upper=env.base.limits[:7,1]-.01;kin.upper[4]=-1.;T,_=kin.fk_jac(anchor[:,:7]);local_anchor=(B.transpose(1,2)@(T[:,:3,3]-s['pos'])[:,:,None]).squeeze(-1);relative_orientation=B.transpose(1,2)@T[:,:3,:3];hook=torch.diag(torch.tensor([-1.,1.,-1.],device=env.device));final_orientation=rotation(pars[:,3:6])@hook;angular_correction=rotation_vector(relative_orientation.transpose(1,2)@final_orientation);safe_anchor=local_anchor.clone();safe_anchor[:,2]=safe_anchor[:,2].clamp_min(.125);left_reference=anchor[:,:7].clone();frozen=anchor.clone()
   active=torch.ones(n,dtype=torch.bool,device=env.device);wins=torch.zeros_like(active);dense=torch.zeros(n,device=env.device);samples=dense.clone();peak=dense.clone();dwell=dense.clone();snapshots=[];frames=[]
   for step in range(400):
    was_alive=active.clone();u_lift=smooth(max(0.,min(1.,step/30.)));u_rotate=smooth(max(0.,min(1.,(step-20)/45.)));u_position=smooth(max(0.,min(1.,(step-65)/100.)));u_hand=smooth(max(0.,min(1.,(step-95)/80.)));u_right=smooth(max(0.,min(1.,step/80.)));current_B=s['R'];outside=torch.lerp(local_anchor,safe_anchor,u_lift);local_goal=torch.lerp(outside,pars[:,:3],u_position);goal=s['pos']+(current_B@local_goal[:,:,None]).squeeze(-1);Rgoal=current_B@relative_orientation@rotation(angular_correction*u_rotate);work=active.nonzero().flatten();error=torch.zeros(n,device=env.device)
    if len(work):left_reference[work],error[work]=kin.solve(left_reference[work],goal[work],Rgoal[work],iterations=5)
    target[:,:7]=left_reference;command=torch.lerp(anchor,target,u_right);command[:,:7]=left_reference;command[:,9:13]=torch.lerp(anchor[:,9:13],pars[:,6:10],u_hand);command[~active]=frozen[~active];_,success,failed,timeout,info=env.advance(command/env.scale[env.stage]);s=info['state'];w=s['weight'];left=(s['bottom_load'][:,0]/(.12*w)).clamp(0,1);right=(s['bottom_load'][:,1]/(.15*w)).clamp(0,1);table=(s['platform_load']/(.15*w)).clamp(0,1);safe=torch.exp(-s['body_force']/3-s['arm_table_force']/3-s['hand_table_force'].sum(-1)/4);pose=torch.exp(-(s['x_error']/.05).square()-(s['yaw']/.2).square()-(s['tilt']/.25).square());stable=torch.exp(-s['speed']/.1-s['spin']/.6);gap=(1-(s['left_gap']-.04).abs()/.035).clamp(0,1);reach=torch.exp(-s['reach'][:,0]/.03)
    quality=(left*right*2+.15*reach*right)*table*safe*pose*stable*gap*(1-(s['right_down']-.045).abs()/.05).clamp(0,1);quality=torch.nan_to_num(quality,nan=0.,posinf=0.,neginf=0.);valid_active=active&~failed;peak=torch.maximum(peak,torch.where(valid_active,quality,0.))
    if step>=80:dense+=torch.where(valid_active,quality,0.);samples+=active
    dwell=torch.maximum(dwell,torch.where(valid_active,env.base.dwell.float(),0.));new=active&success&~failed;wins|=new
    if new.any():ix=new.nonzero().flatten();snapshots.append(dict(indices=ix.cpu(),states=capture(env.base,ix)))
    retired=active&(failed|timeout|success)
    if retired.any():frozen[retired]=torch.nan_to_num(env.base.robot.data.joint_pos[retired][:,env.base.ids],nan=0.,posinf=0.,neginf=0.).clamp(env.base.limits[:,0],env.base.limits[:,1])
    active&=~(failed|timeout|success)
    if step%40==0:frames.append(dict(step=step,states=capture(env.base,ids),alive=was_alive.cpu(),gate=info['gate'].cpu(),failed=failed.cpu(),bottom=s['bottom_load'].cpu(),side=s['side_support_load'].cpu(),weight=s['weight'].cpu(),body=s['body_force'].cpu(),body_by_arm=torch.stack([env.base.scene['box_contact'].data.force_matrix_w[:,0,[34+i for i,name in enumerate(ARM_BODIES)if name.startswith(side+'_')]].norm(dim=-1).sum(-1)for side in ['L','R']],-1).cpu(),actual_palms=s['palms'].cpu(),actual_palm_R=s['palm_R'].cpu(),hand_table=s['hand_table_force'].cpu(),table=s['platform_load'].cpu(),reach=s['reach'].cpu(),left_gap=s['left_gap'].cpu(),right_down=s['right_down'].cpu(),roll=s['roll'].cpu(),speed=s['speed'].cpu(),spin=s['spin'].cpu(),dwell=env.base.dwell.cpu()))
    if step%80==0:print('BOX_FRAME_INSERT',iteration,step,'wins',int(wins.sum()),'alive',int(active.sum()),flush=True)
    if not active.any():break
   individual=30*wins.float()+2*peak+2*dense/samples.clamp_min(1)+.5*(dwell/15).clamp_max(1);score=individual.reshape(a.candidates,a.cases).mean(-1);elite=score.topk(max(6,a.candidates//8)).indices;winner=int(score.argmax());value=float(score[winner]);mean=.25*mean+.75*params[elite].mean(0);std=(.3*std+.7*params[elite].std(0,unbiased=False)).clamp_min(minimum);row=dict(iteration=iteration,best_score=value,strict_Insert_wins=int(wins.reshape(a.candidates,a.cases)[winner].sum()),cases=a.cases,candidates=a.candidates,total_wins=int(wins.sum()),seconds=time.time()-began,object_write_attempts=len(attempted));results.append(row)
   torch.save(dict(fixed_left_params=fixed_left.cpu(),params=params.cpu(),scores=score.cpu(),wins=wins.cpu(),captured_insert_states=snapshots,mean=mean.cpu(),std=std.cpu(),source_open_states=open_states,frames=frames,right_goal_position=right_goal.cpu(),right_ik_error=right_error.cpu(),source_history=open_history,source_ages=ages,anchor=anchor.cpu(),target=target.cpu(),ik_error=error.cpu()),a.output/f'iteration-{iteration}.pt')
   if value>best:best=value;best_params=params[winner].clone();torch.save(dict(fixed_left_params=fixed_left.cpu(),params=params[winner].cpu(),score=value,iteration=iteration,result=row),a.output/'best.pt')
   (a.output/'results.json').write_text(json.dumps(results,indent=2));print('BOX_FRAME_CEM_RESULT',json.dumps(row),flush=True)
   if(a.output/'STOP').exists():break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
