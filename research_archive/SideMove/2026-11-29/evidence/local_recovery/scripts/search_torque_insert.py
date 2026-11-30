"""Robot-only continuous-branch Insert feasibility search on real Torque Push endpoints."""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--candidates',type=int,default=48);p.add_argument('--cases',type=int,default=8);p.add_argument('--iterations',type=int,default=12);p.add_argument('--seed',type=int,default=271128)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import load_banks
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.joint.state import capture
 torch.set_num_threads(4);torch.manual_seed(a.seed);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path']);n=a.candidates*a.cases;env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));ids=torch.arange(n,device=env.device);groups=ids//a.cases
 count=int(ck['bank']['policy_count'][1]);source=torch.linspace(0,count-1,a.cases+2).long()[1:-1].repeat(a.candidates);starts=ck['bank']['policy'][1,source]
 mean=torch.tensor([0,.03,.005,0,.01,-.045,0,0,-.045]+[0.]*6+[0.,0.,.1,.1,.1,.1]+[0.]*6,device=env.device)
 std=torch.tensor([.012,.018,.012,.015,.020,.020,.012,.012,.015]+[.12]*6+[.12]*12,device=env.device)
 low=torch.tensor([-.04,0.,-.02,-.04,-.035,-.10,-.04,-.04,-.085]+[-.4]*6+[-.4]*12,device=env.device);high=torch.tensor([.04,.08,.04,.04,.055,-.01,.04,.04,-.015]+[.4]*6+[.4]*12,device=env.device)
 minimum=torch.tensor([.002]*9+[.025]*6+[.025]*12,device=env.device);original=None;results=[];best=-float('inf');began=time.time()
 def rotation(rv):
  theta=rv.norm(dim=-1).clamp_min(1e-8);axis=rv/theta[:,None];K=torch.zeros(n,3,3,device=env.device);K[:,0,1]=-axis[:,2];K[:,0,2]=axis[:,1];K[:,1,0]=axis[:,2];K[:,1,2]=-axis[:,0];K[:,2,0]=-axis[:,1];K[:,2,1]=axis[:,0]
  return torch.eye(3,device=env.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
 def smooth(t):return t*t*(3-2*t)
 with torch.no_grad():
  for iteration in range(a.iterations):
   params=(mean+std*torch.randn(a.candidates,27,device=env.device)).clamp(low,high);params[0]=mean;pars=params[groups]
   if original is not None:unguard(env,original)
   env.restore(starts,ids,torch.full_like(ids,1));original,attempted=guards(env);anchor=env.base.targets.clone();release=anchor.clone();insert=anchor.clone();s=env.state();B=s['R']
   for side in [0,1]:
    offset=side*13;sl=slice(offset,offset+7);kin=env.base.arms[side];kin.lower=env.base.limits[sl,0]+.01;kin.upper=env.base.limits[sl,1]-.01;kin.upper[4]=-1.;q=anchor[:,sl];T,_=kin.fk_jac(q)
    v1=pars[:,:3] if side==0 else pars[:,6:9];v2=pars[:,3:6] if side==0 else pars[:,6:9];Rgoal=B@rotation(pars[:,9+side*3:12+side*3])@B.transpose(1,2)@T[:,:3,:3]
    goal1=T[:,:3,3]+(B@v1[:,:,None]).squeeze(-1);goal2=T[:,:3,3]+(B@v2[:,:,None]).squeeze(-1)
    q1,_=kin.solve(q,goal1,T[:,:3,:3] if side==0 else Rgoal,iterations=80);q2,_=kin.solve(q1,goal2,Rgoal,iterations=100);release[:,sl]=q1;insert[:,sl]=q2;hand=slice(offset+7,offset+13);insert[:,hand]=anchor[:,hand]+pars[:,15+side*6:21+side*6]
   active=torch.ones(n,dtype=torch.bool,device=env.device);wins=torch.zeros_like(active);opened=wins.clone();dense=torch.zeros(n,device=env.device);samples=dense.clone();opening_peak=dense.clone();peak=dense.clone();dwell=dense.clone();snapshots=[]
   for step in range(400):
    target=torch.lerp(anchor,release,smooth(min(1.,step/60.))) if step<60 else torch.lerp(release,insert,smooth(min(1.,(step-60)/100.)))
    _,success,failed,timeout,info=env.advance(target/env.scale[env.stage]);s=info['state'];w=s['weight'];opened|=s['natural_open_history']&active
    right=(s['bottom_load'][:,1]/(.15*w)).clamp(0,1);left=(s['bottom_load'][:,0]/(.12*w)).clamp(0,1);table=(s['platform_load']/(.15*w)).clamp(0,1);safe=torch.exp(-s['body_force']/3-s['arm_table_force']/3-s['hand_table_force'].sum(-1)/4);pose=torch.exp(-(s['x_error']/.05).square()-(s['yaw']/.2).square()-(s['tilt']/.25).square());stable=torch.exp(-s['speed']/.1-s['spin']/.6)
    op=(s['left_gap']/.025).clamp(0,1)*(s['roll']/.06).clamp(0,1)*(s['right_down']/.025).clamp(0,1)*right*table*(1-s['left_up_force']/(.2*w)).clamp(0,1)*safe*pose
    opening_peak=torch.maximum(opening_peak,op*active)
    quality=left*right*table*safe*pose*stable*s['natural_open_history'].float()*(1-(s['left_gap']-.04).abs()/.035).clamp(0,1)*(1-(s['right_down']-.045).abs()/.05).clamp(0,1)
    peak=torch.maximum(peak,quality*active)
    if step>=140:dense+=quality*active;samples+=active
    dwell=torch.maximum(dwell,env.base.dwell.float());new=active&success&~failed;wins|=new
    if new.any():ix=new.nonzero().flatten();snapshots.append(dict(indices=ix.cpu(),states=capture(env.base,ix)))
    active&=~(failed|timeout|success)
    if step%100==0:print('INSERT_SEARCH',iteration,step,'opened',int(opened.sum()),'success',int(wins.sum()),'alive',int(active.sum()),flush=True)
    if not active.any():break
   individual=30*wins.float()+2*opened.float()+3*opening_peak+2*peak+2*dense/samples.clamp_min(1)+.5*(dwell/15).clamp_max(1);score=individual.reshape(a.candidates,a.cases).mean(-1);elite=score.topk(max(6,a.candidates//8)).indices;winner=int(score.argmax());value=float(score[winner]);mean=.25*mean+.75*params[elite].mean(0);std=(.3*std+.7*params[elite].std(0,unbiased=False)).clamp_min(minimum)
   row=dict(iteration=iteration,best_score=value,strict_Insert_wins=int(wins.reshape(a.candidates,a.cases)[winner].sum()),opened=int(opened.reshape(a.candidates,a.cases)[winner].sum()),cases=a.cases,candidates=a.candidates,total_wins=int(wins.sum()),seconds=time.time()-began,object_write_attempts=len(attempted));results.append(row)
   torch.save(dict(params=params.cpu(),score=score.cpu(),wins=wins.cpu(),opened=opened.cpu(),states=snapshots,source_indices=source,anchor=anchor.cpu(),release=release.cpu(),insert=insert.cpu(),mean=mean.cpu(),std=std.cpu()),a.output/f'iteration-{iteration}.pt')
   if value>best:best=value;torch.save(dict(params=params[winner].cpu(),score=value,iteration=iteration,result=row),a.output/'best.pt')
   (a.output/'results.json').write_text(json.dumps(results,indent=2));print('INSERT_CEM_RESULT',json.dumps(row),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
