"""CEM physical-feasibility search on frozen real Insert endpoints; no object aid."""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--candidates',type=int,default=64);p.add_argument('--cases',type=int,default=8);p.add_argument('--iterations',type=int,default=12);p.add_argument('--seed',type=int,default=2711);p.add_argument('--profile',choices=['Ultra','torque'],default='torque');p.add_argument('--predecessor-bank',type=Path,required=True);p.add_argument('--initial-parameters',type=Path,required=True);p.add_argument('--right-inward-shift',type=float,default=.012)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True)
if a.profile=='torque':os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
app=AppLauncher(a)
try:
 import torch,numpy as np
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.joint.state import capture
 torch.set_num_threads(4);torch.manual_seed(a.seed)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);n=a.candidates*a.cases
 if a.profile=='Ultra':env,payload,_=runner.setup_environment(cfg,payload,n,a.device)
 else:env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 predecessor=torch.load(a.predecessor_bank,map_location='cpu',weights_only=False);source=predecessor['states'];assert predecessor['physically_validated']and len(source)>=4;count=len(source);assert a.cases<=count;ix=torch.randperm(count)[:a.cases].repeat(a.candidates);starts=source[ix]
 ids=torch.arange(n,device=env.device);groups=ids//a.cases
 initial_parameters=torch.load(a.initial_parameters,map_location=env.device,weights_only=False)['params'];mean=initial_parameters.clone();mean[13]+=a.right_inward_shift
 std=torch.tensor(([.012,.018,.012,.14,.14,.14]+[.22]*6)*2+[.035],device=env.device)
 low=torch.tensor(([-.035,-.06,-.025,-.4,-.4,-.4]+[-.6]*6)*2+[.05],device=env.device);high=-low;low[-1]=.055;high[-1]=.20
 original=None;allresults=[];best=-float('inf');began=time.time()
 def smooth(x):return x*x*(3-2*x)
 with torch.no_grad():
  for iteration in range(a.iterations):
   params=(mean+torch.randn(a.candidates,25,device=env.device)*std).clamp(low,high);params[0]=mean
   if iteration==0:
    params[1]=initial_parameters
    params[2]=initial_parameters;params[2,12:24]=0.;params[2,13]=a.right_inward_shift
    params[3]=initial_parameters;params[3,15:18]=0.
    params[4]=initial_parameters;params[4,12:24]=0.
    params[5]=initial_parameters;params[5,15:18]=0.;params[5,13]+=a.right_inward_shift
   pars=params[groups]
   if original is not None:unguard(env,original)
   env.restore(starts,ids,torch.full_like(ids,2));original,attempted=guards(env)
   anchor=env.base.targets.clone();close=anchor.clone();lifted=anchor.clone();s=env.state();errors=[]
   for side in (0,1):
    offset=side*13;sl=slice(offset,offset+7);kin=env.base.arms[side];q=anchor[:,sl];kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01
    if bool((q[:,4]<0).all()):kin.upper[4]=-1.
    elif bool((q[:,4]>0).all()):kin.lower[4]=1.
    else:raise ValueError('Qualified predecessor cohort mixes wrist branches; split before search')
    T,_=kin.fk_jac(q);v=pars[:,side*12:side*12+3];rv=pars[:,side*12+3:side*12+6]
    theta=rv.norm(dim=-1).clamp_min(1e-8);axis=rv/theta[:,None];K=torch.zeros(n,3,3,device=env.device);K[:,0,1]=-axis[:,2];K[:,0,2]=axis[:,1];K[:,1,0]=axis[:,2];K[:,1,2]=-axis[:,0];K[:,2,0]=-axis[:,1];K[:,2,1]=axis[:,0]
    rot=torch.eye(3,device=env.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
    goal=T[:,:3,3]+(s['R']@v[:,:,None]).squeeze(-1);rotation=s['R']@rot@s['R'].transpose(1,2)@T[:,:3,:3]
    qc,_=kin.solve(q,goal,rotation,iterations=80)
    up=torch.zeros_like(goal);up[:,2]=pars[:,24]
    ql,_=kin.solve(qc,goal+up,rotation,iterations=100);close[:,sl]=qc;lifted[:,sl]=ql
    close[:,offset+7:offset+13]=anchor[:,offset+7:offset+13]+pars[:,side*12+6:side*12+12];lifted[:,offset+7:offset+13]=close[:,offset+7:offset+13]
    actual,_=kin.fk_jac(ql);errors.append((actual[:,:3,3]-goal-up).norm(dim=-1))
   active=torch.ones(n,dtype=torch.bool,device=env.device);liftwins=torch.zeros_like(active);holdwins=liftwins.clone();dense=torch.zeros(n,device=env.device);peak=dense.clone();samples=dense.clone();dwell=dense.clone();states=[];frames=[];frozen=anchor.clone()
   for step in range(580):
    target=torch.lerp(anchor,close,smooth(min(1.,step/50.))) if step<50 else torch.lerp(close,lifted,smooth(min(1.,(step-50)/120.)))
    target[~active]=frozen[~active];old=env.stage.clone();_,success,failed,timeout,info=env.advance(target/env.scale[env.stage]);s=info['state'];w=s['weight']
    under=(s['bottom_load']/(.30*w[:,None])).clamp(0,1).amin(-1);side=(s['side_support_load']/(.03*w[:,None])).clamp(0,1).amin(-1)
    air=(s['clearance']/.055).clamp(0,1)*(1-s['platform_load']/w).clamp(0,1)
    safe=torch.exp(-s['body_force']/3-s['arm_table_force']/3-s['hand_table_force'].sum(-1)/4)
    stable=torch.exp(-s['speed']/.15-s['spin']/.8-(s['tilt']/.35).square())
    physical=torch.nan_to_num(under*(.2+.8*side)*air*safe*stable,nan=0.,posinf=0.,neginf=0.)
    if step>=160:
     dense+=torch.where(active,physical,0.);samples+=active;peak=torch.maximum(peak,torch.where(active,physical,0.))
    dwell=torch.maximum(dwell,torch.where(active&(old==2),env.base.dwell.float(),0.))
    win=active&success&~failed;new=win&(old==2);liftwins|=new
    if new.any():
     ni=new.nonzero().flatten();states.append(dict(indices=ni.cpu(),states=capture(env.base,ni)));env.enter(ni,torch.full_like(ni,3))
    holdwins|=win&(old==3);retired=active&(failed|timeout|(win&(old==3)))
    if retired.any():frozen[retired]=torch.nan_to_num(env.base.robot.data.joint_pos[retired][:,env.base.ids],nan=0.,posinf=0.,neginf=0.).clamp(env.base.limits[:,0],env.base.limits[:,1])
    active&=~retired
    if step%50==0:frames.append(dict(step=step,alive=active.cpu().clone(),stage=env.stage.cpu().clone(),states=capture(env.base,ids),**{k:s[k].cpu().clone()for k in ['clearance','bottom_load','side_support_load','weight','body_force','arm_table_force','hand_table_force','platform_load','speed','spin','tilt','palm_gap']}))
    if step%100==0:print('SEARCH',iteration,step,'lift',int(liftwins.sum()),'hold',int(holdwins.sum()),'alive',int(active.sum()),flush=True)
    if not active.any():break
   individual=20*holdwins.float()+5*liftwins.float()+2*dense/samples.clamp_min(1)+peak+.3*(dwell/25).clamp_max(1)
   scores=individual.reshape(a.candidates,a.cases).mean(-1);elite=scores.topk(max(6,a.candidates//8)).indices;winner=int(scores.argmax());value=float(scores[winner])
   mean=.25*mean+.75*params[elite].mean(0);std=(.3*std+.7*params[elite].std(0,unbiased=False)).clamp_min(torch.tensor(([.002]*3+[.025]*3+[.04]*6)*2+[.004],device=env.device))
   row=dict(iteration=iteration,best_score=value,lift=int(liftwins.reshape(a.candidates,a.cases)[winner].sum()),hold=int(holdwins.reshape(a.candidates,a.cases)[winner].sum()),candidates=a.candidates,cases=a.cases,mean_score=float(scores.mean()),seconds=time.time()-began,object_write_attempts=len(attempted));allresults.append(row)
   torch.save(dict(params=params.cpu(),scores=scores.cpu(),individual=individual.cpu(),lift=liftwins.cpu(),hold=holdwins.cpu(),mean=mean.cpu(),std=std.cpu(),source_indices=ix,anchor=anchor.cpu(),close=close.cpu(),lifted=lifted.cpu(),captured_lift_states=states,frames=frames,ik_error=torch.stack(errors,-1).cpu()),a.output/f'iteration-{iteration}.pt')
   if value>best:best=value;torch.save(dict(params=params[winner].cpu(),score=value,iteration=iteration,protocol='Strict original Lift and Hold; real Insert endpoints; original physics; no object writes',result=row),a.output/'best.pt')
   (a.output/'results.json').write_text(json.dumps(allresults,indent=2));print('CEM_RESULT',json.dumps(row),flush=True)
   if(a.output/'STOP').exists():break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
