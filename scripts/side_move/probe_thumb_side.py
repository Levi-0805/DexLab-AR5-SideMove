"""Native two-thumb sweep: unfold from certified four-finger grasps without box aid."""
import argparse,json,sys,os,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=128)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.stage1_probe.scene import contact_points
 from ar5.tasks.side_move.hand_synergy import finger_support,support_quality
 from ar5.tasks.side_move.fourfinger_training import PreparedGraspEnv
 torch.set_num_threads(4);a.output.mkdir(parents=True,exist_ok=True)
 cfg=json.loads((ROOT/'artifacts/fourfinger_slow/config.json').read_text());payload,_=runner.load_banks(ROOT/cfg['bank_path'])
 env,_,_=runner.setup_environment(cfg,payload,a.num_envs,a.device);b=env.base
 seeds=torch.load(ROOT/'artifacts/fourfinger_slow/seeds.pt',weights_only=False,map_location='cpu')
 prep=PreparedGraspEnv(env,seeds);ids=torch.arange(a.num_envs,device=a.device);which=ids%2;groups=ids//2
 env.restore(seeds['states'][which.cpu()],ids,torch.full_like(ids,3));b.servo.restore(ids,seeds['servo'][which.cpu()].to(a.device))
 initial=b.targets.clone();start=env.state()['pos'].clone();prep.seed_id.copy_(which)
 names=[b.robot.joint_names[i] for i in b.ids];thumb=torch.tensor([[names.index(f'{s}_hand_Joint{i}') for i in [0,1]] for s in 'LR'],device=a.device)
 targets=torch.stack((torch.linspace(0,1.25,8,device=a.device)[groups//8],torch.linspace(.05,.70,8,device=a.device)[groups%8]),-1)
 rows=[];settled=None;settled_servo=None;physical=torch.ones(a.num_envs,dtype=torch.bool,device=a.device)
 original,attempts=guards(env)
 try:
  for step in range(500):
   t=max(0.,min(1.,(step-25)/125));blend=t*t*(3-2*t)
   b.targets.copy_(initial)
   for hand in range(2):b.targets[:,thumb[hand]]=initial[:,thumb[hand]]+(targets-initial[:,thumb[hand]])*blend
   # Last 5 s includes a slow physical 6 cm reference lift and retention.
   u=max(0.,min(20.,(step-200)/150*20));j=min(19,int(u));f=u-j
   ref=prep.paths[j,which]*(1-f)+prep.paths[j+1,which]*f
   b.targets[:,b.arm_columns]=ref[:,b.arm_columns]
   b.physics();s=env.state()
   points,forces=contact_points(b.scene['box_contact'],a.num_envs,b.physics_dt)
   loads=finger_support(points,forces,b.box.data.root_pos_w,s['R']);quality=support_quality(loads,s['weight'])
   # Sidewall-normal contact on distal thumb bodies only, not palm/proximal housing.
   local=torch.einsum('nfki,nij->nfkj',points-b.box.data.root_pos_w[:,None,None],s['R'])
   fl=torch.einsum('nfki,nij->nfkj',forces,s['R']);side=[]
   for hand,sign in enumerate([1.,-1.]):
    sl=slice(hand*17+3,hand*17+5);pos=local[:,sl];force=fl[:,sl];normal=(-sign*force[...,1]).clamp_min(0)
    valid=(pos[...,1]-sign*.320).abs()<.016
    valid&=(pos[...,0].abs()<.185)&(pos[...,2].abs()<.0625)&(normal>.5*force.norm(dim=-1))
    side.append(torch.where(valid,normal,0.).sum((1,2)))
   side=torch.stack(side,-1);four=quality['qualified'].all(-1)
   safe=(s['clearance']>.035)&(s['platform_load']<.05*s['weight'])&(s['tilt']<.35)&(s['speed']<.12)&(s['spin']<.7)
   safe&=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)
   physical&=torch.isfinite(s['pos']).all(-1)&(s['tilt']<.55)&(s['speed']<.6)
   thumb_good=(side>.02*s['weight'][:,None]).all(-1)&(side<1.5*s['weight'][:,None]).all(-1)
   rows.append(dict(step=step,four=four.cpu(),safe=safe.cpu(),thumb=side.cpu(),qualified=(four&safe&thumb_good).cpu(),
                    speed=s['speed'].cpu(),gain=(s['pos'][:,2]-start[:,2]).cpu(),loads=loads.cpu(),all_thumb=s['thumb_side_load'].cpu()))
   if step==199:settled=capture(b,ids);settled_servo=b.servo.capture(ids).cpu()
   if step%100==0:print('THUMB_SWEEP',step,'four',int(four.sum()),'thumb',int(thumb_good.sum()),'both',int((four&safe&thumb_good).sum()),flush=True)
 finally:unguard(env,original)
 trace={k:torch.stack([v[k] for v in rows]) for k in rows[0] if k!='step'}
 score=trace['qualified'][-150:].float().mean(0);gain=trace['gain'][-1]-trace['gain'][199]
 accepted=(score>=.95)&(gain>.045)&physical.cpu()
 out=dict(targets=targets.cpu(),source_ids=which.cpu(),trace=trace,settled_states=settled,settled_servo=settled_servo,final_states=capture(b,ids),
          final_servo=b.servo.capture(ids).cpu(),accepted=accepted,physical_valid=physical.cpu(),object_write_attempts=len(attempts))
 torch.save(out,a.output/'sweep.pt')
 best=score.argsort(descending=True)[:12]
 report=dict(candidates=a.num_envs,qualified=int(accepted.sum()),object_write_attempts=len(attempts),
             top=[dict(lane=int(i),target=targets[i].tolist(),fraction=float(score[i]),gain=float(gain[i]),thumb=trace['thumb'][-150:,i].mean(0).tolist(),four_fraction=float(trace['four'][-150:,i].float().mean())) for i in best])
 runner.atomic_json(a.output/'summary.json',report);print('THUMB_RESULT',json.dumps(report),flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
