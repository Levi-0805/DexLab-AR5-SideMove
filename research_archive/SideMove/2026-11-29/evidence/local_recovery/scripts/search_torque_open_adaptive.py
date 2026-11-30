"""Condition-triggered real opening replay -> box-frame insertion search.
Preserve the actual original Stage1 age/right-height/history across subphase
replay. Only robot joint commands after resets; original15tick Insert gate.
"""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--opener',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--candidates',type=int,default=48);p.add_argument('--cases',type=int,default=8);p.add_argument('--iterations',type=int,default=12);p.add_argument('--seed',type=int,default=271131)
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
 torch.set_num_threads(4);torch.manual_seed(a.seed);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path']);n=a.candidates*a.cases;env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));ids=torch.arange(n,device=env.device);case=ids%a.cases
 count=int(ck['bank']['policy_count'][1]);source_ix=torch.linspace(0,count-1,a.cases+2).long()[1:-1];starts=ck['bank']['policy'][1,source_ix][case.cpu()];env.restore(starts,ids,torch.ones_like(ids));history={name:getattr(env,name).clone()for name in ['initial_right_z','start_pos','goal_pos','start_yaw']};original,attempted=guards(env);anchor=env.base.targets.clone();release=anchor.clone();insert=anchor.clone();s=env.state();B=s['R'];par=torch.load(a.opener,map_location=env.device,weights_only=False)['params'];pars=par[None].expand(n,-1)
 def rotation(rv):
  theta=rv.norm(dim=-1).clamp_min(1e-8);axis=rv/theta[:,None];K=torch.zeros(len(rv),3,3,device=env.device);K[:,0,1]=-axis[:,2];K[:,0,2]=axis[:,1];K[:,1,0]=axis[:,2];K[:,1,2]=-axis[:,0];K[:,2,0]=-axis[:,1];K[:,2,1]=axis[:,0]
  return torch.eye(3,device=env.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
 def smooth(t):return t*t*(3-2*t)
 with torch.no_grad():
  for side in [0,1]:
   off=side*13;sl=slice(off,off+7);kin=env.base.arms[side];kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01;kin.upper[4]=-1.;q=anchor[:,sl];T,_=kin.fk_jac(q);v1=pars[:,:3]if side==0 else pars[:,6:9];v2=pars[:,3:6]if side==0 else pars[:,6:9];Rgoal=B@rotation(pars[:,9+side*3:12+side*3])@B.transpose(1,2)@T[:,:3,:3];p1=T[:,:3,3]+(B@v1[:,:,None]).squeeze(-1);p2=T[:,:3,3]+(B@v2[:,:,None]).squeeze(-1);q1,_=kin.solve(q,p1,T[:,:3,:3]if side==0 else Rgoal,iterations=80);q2,_=kin.solve(q1,p2,Rgoal,iterations=100);release[:,sl]=q1;insert[:,sl]=q2;insert[:,off+7:off+13]=anchor[:,off+7:off+13]+pars[:,15+side*6:21+side*6]
  saved=torch.zeros(n,starts.shape[-1]);saved_age=torch.zeros(n,dtype=torch.long);saved_mask=torch.zeros(n,dtype=torch.bool,device=env.device);freeze=anchor.clone();streak=torch.zeros(n,dtype=torch.long,device=env.device);began=time.time();open_rows=[]
  for step in range(160):
   target=torch.lerp(anchor,release,smooth(min(1.,step/60.)))if step<60 else torch.lerp(release,insert,smooth(min(1.,(step-60)/100.)));target[saved_mask]=freeze[saved_mask];_,success,failed,timeout,info=env.advance(target/env.scale[env.stage]);s=info['state'];natural=insertion.natural_open(s);streak=torch.where(natural,streak+1,0);new=(~saved_mask)&(streak>=1)&~failed
   if new.any():
    ix=new.nonzero().flatten();saved[ix.cpu()]=capture(env.base,ix);saved_age[ix.cpu()]=env.base.age[ix].cpu();freeze[ix]=env.base.targets[ix];saved_mask[ix]=True
    for j in ix.cpu().tolist():open_rows.append(dict(env=j,case=int(case[j]),step=step,left_gap=float(s['left_gap'][j]),roll=float(s['roll'][j]),right_down=float(s['right_down'][j]),left_under_N=float(s['bottom_load'][j,0]),right_under_N=float(s['bottom_load'][j,1]),weight_N=float(s['weight'][j])))
   if step%40==0:print('REAL_OPEN_COLLECTION',step,'captured',int(saved_mask.sum()),flush=True)
   if all(bool((saved_mask&(case==c)).any())for c in range(a.cases)):break
  torch.save(dict(states=saved,captured=saved_mask.cpu(),age=saved_age,history={name:value.cpu()for name,value in history.items()},measured_rows=open_rows),a.output/'all-observed-opening-states.pt');missing=[c for c in range(a.cases)if not bool((saved_mask&(case==c)).any())];assert not missing,('No original natural-opening event for cases',missing);chosen=torch.stack([(saved_mask&(case==c)).nonzero()[0,0]for c in range(a.cases)]);open_states=saved[chosen.cpu()];ages=saved_age[chosen.cpu()];open_history={name:value[chosen].cpu()for name,value in history.items()};right_goals=insert[chosen,13:26].cpu();torch.save(dict(states=open_states,age=ages,history=open_history,source_Push_indices=source_ix,right_final_goals=right_goals,opener_params=par.cpu(),natural_open_consecutive_ticks=1,measured_open_rows=open_rows,object_write_attempts=len(attempted)),a.output/'real-opening-bank.pt');print('OPEN_BANK_QUALIFIED',len(open_states),'ages',ages.tolist(),flush=True)
  # Left root goal is in the CURRENT measured box frame. The previous failed
  # coarse search used a world-frame lowering offset while the box was tipping.
  mean=torch.tensor([0.,.35,.075]+[0.]*3+[.45]*4,device=env.device);std=torch.tensor([.015,.025,.020]+[.16]*3+[.30]*4,device=env.device);low=torch.tensor([-.055,.31,.025]+[-.45]*3+[0.]*4,device=env.device);high=torch.tensor([.055,.42,.135]+[.45]*3+[1.4]*4,device=env.device);minimum=torch.tensor([.002]*3+[.025]*3+[.04]*4,device=env.device);results=[];best=-float('inf')
  for iteration in range(a.iterations):
   unguard(env,original);params=(mean+std*torch.randn(a.candidates,10,device=env.device)).clamp(low,high);params[0]=mean;pars=params[ids//a.cases];env.restore(open_states[case.cpu()],ids,torch.ones_like(ids))
   for name,value in open_history.items():getattr(env,name).copy_(value[case.cpu()].to(env.device))
   env.base.age.copy_(ages[case.cpu()].to(env.device));env.opened.fill_(True) # replay the genuinely observed opening history, not an invented event
   original,attempted=guards(env);anchor=env.base.targets.clone();target=anchor.clone();target[:,13:26]=right_goals[case.cpu()].to(env.device);target[:,9:13]=pars[:,6:10];s=env.state();B=s['R'];kin=env.base.arms[0];T,_=kin.fk_jac(anchor[:,:7]);local_anchor=(B.transpose(1,2)@(T[:,:3,3]-s['pos'])[:,:,None]).squeeze(-1);relative_orientation=B.transpose(1,2)@T[:,:3,:3];left_reference=anchor[:,:7].clone()
   active=torch.ones(n,dtype=torch.bool,device=env.device);wins=torch.zeros_like(active);dense=torch.zeros(n,device=env.device);samples=dense.clone();peak=dense.clone();dwell=dense.clone();snapshots=[]
   for step in range(240):
    u=smooth(max(0.,min(1.,(step-10)/80.)));current_B=s['R'];local_goal=torch.lerp(local_anchor,pars[:,:3],u);goal=s['pos']+(current_B@local_goal[:,:,None]).squeeze(-1);Rgoal=current_B@rotation(pars[:,3:6]*u)@relative_orientation;left_reference,error=kin.solve(left_reference,goal,Rgoal,iterations=4);target[:,:7]=left_reference;command=torch.lerp(anchor,target,u);command[:,:7]=left_reference;_,success,failed,timeout,info=env.advance(command/env.scale[env.stage]);s=info['state'];w=s['weight'];left=(s['bottom_load'][:,0]/(.12*w)).clamp(0,1);right=(s['bottom_load'][:,1]/(.15*w)).clamp(0,1);table=(s['platform_load']/(.15*w)).clamp(0,1);safe=torch.exp(-s['body_force']/3-s['arm_table_force']/3-s['hand_table_force'].sum(-1)/4);pose=torch.exp(-(s['x_error']/.05).square()-(s['yaw']/.2).square()-(s['tilt']/.25).square());stable=torch.exp(-s['speed']/.1-s['spin']/.6);gap=(1-(s['left_gap']-.04).abs()/.035).clamp(0,1);reach=torch.exp(-s['reach'][:,0]/.03)
    quality=(left*right*2+.15*reach*right)*table*safe*pose*stable*gap*(1-(s['right_down']-.045).abs()/.05).clamp(0,1);peak=torch.maximum(peak,quality*active)
    if step>=80:dense+=quality*active;samples+=active
    dwell=torch.maximum(dwell,env.base.dwell.float());new=active&success&~failed;wins|=new
    if new.any():ix=new.nonzero().flatten();snapshots.append(dict(indices=ix.cpu(),states=capture(env.base,ix)))
    active&=~(failed|timeout|success)
    if step%80==0:print('BOX_FRAME_INSERT',iteration,step,'wins',int(wins.sum()),'alive',int(active.sum()),flush=True)
    if not active.any():break
   individual=30*wins.float()+2*peak+2*dense/samples.clamp_min(1)+.5*(dwell/15).clamp_max(1);score=individual.reshape(a.candidates,a.cases).mean(-1);elite=score.topk(max(6,a.candidates//8)).indices;winner=int(score.argmax());value=float(score[winner]);mean=.25*mean+.75*params[elite].mean(0);std=(.3*std+.7*params[elite].std(0,unbiased=False)).clamp_min(minimum);row=dict(iteration=iteration,best_score=value,strict_Insert_wins=int(wins.reshape(a.candidates,a.cases)[winner].sum()),cases=a.cases,candidates=a.candidates,total_wins=int(wins.sum()),seconds=time.time()-began,object_write_attempts=len(attempted));results.append(row)
   torch.save(dict(params=params.cpu(),scores=score.cpu(),wins=wins.cpu(),captured_insert_states=snapshots,mean=mean.cpu(),std=std.cpu(),source_open_states=open_states,right_final_goals=right_goals,source_history=open_history,source_ages=ages,anchor=anchor.cpu(),target=target.cpu(),ik_error=error.cpu()),a.output/f'iteration-{iteration}.pt')
   if value>best:best=value;torch.save(dict(params=params[winner].cpu(),score=value,iteration=iteration,result=row),a.output/'best.pt')
   (a.output/'results.json').write_text(json.dumps(results,indent=2));print('BOX_FRAME_CEM_RESULT',json.dumps(row),flush=True)
   if(a.output/'STOP').exists():break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
