"""Diagnostic replay of existing development proposals; never runs a policy."""
import argparse,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--proposals',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=128)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.state import unpack
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.robot_profile import lab_ready
 from ar5.lab_control import LAG_LIMIT
 torch.set_num_threads(4);torch.manual_seed(20261125)
 env=JointEnv(a.num_envs,a.device,20261125,holding_ready=lab_ready(3));b=env.base;ids=torch.arange(a.num_envs,device=a.device)
 proposal=torch.load(a.proposals,map_location='cpu',weights_only=False);selected=proposal['valid'].nonzero().flatten();reorder=[proposal['joint_names'].index(n)for n in b.robot.joint_names]
 records=[]
 with torch.no_grad():
  for start in range(0,len(selected),a.num_envs):
   indices=selected[start:start+a.num_envs];n=len(indices);repeat=torch.arange(a.num_envs)%n
   states=unpack(proposal['states'][indices[repeat]]);states['q']=states['q'][:,reorder];states['qd']=states['qd'][:,reorder]
   b.restore(states,ids);b.scene.write_data_to_sim();b.sim.forward();b.scene.update(b.physics_dt)
   servo=b.servo;q=b.robot.data.joint_pos[:,servo.ids];preload=b.robot.root_physx_view.get_gravity_compensation_forces()[:,servo.ids]-servo.gravity()
   reference=(q+preload/(servo.kp*servo.kp_factor)).clamp(q-LAG_LIMIT,q+LAG_LIMIT).clamp(servo.low,servo.high)
   b.targets[:,servo.action_ids]=reference;servo.reference[:]=reference;servo.tau[:]=(servo.kp*servo.kp_factor*(reference-q)).clamp(-servo.cap,servo.cap)
   env.enter(ids,torch.zeros_like(ids));original,attempted=guards(env);violations={};peaks={}
   try:
    for tick in range(10):
     b.physics()
     if tick<7:continue
     s=env.state()
     criteria=dict(body_force=s['body_force']<2,arm_table=s['arm_table_force']<2,hand_table=(s['hand_table_force']<3).all(-1),linear_speed=s['speed']<.15,angular_speed=s['spin']<1,tilt=s['tilt']<.4,table_support=s['platform_load']>.5*s['weight'],com_edge=s['com_edge']<-.10)
     for key,ok in criteria.items():violations[key]=violations.get(key,torch.zeros_like(ok))|~ok
     metrics=dict(body_force=s['body_force'],arm_table_force=s['arm_table_force'],hand_table_force=s['hand_table_force'].amax(-1),speed=s['speed'],spin=s['spin'],tilt=s['tilt'])
     for key,value in metrics.items():peaks[key]=torch.maximum(peaks.get(key,torch.zeros_like(value)),value)
   finally:unguard(env,original)
   assert not attempted
   for j,ix in enumerate(indices.tolist()):
    records.append(dict(index=ix,level=int(proposal['level'][ix]),offset=proposal['offset'][ix].tolist(),failed=[key for key,v in violations.items() if bool(v[j])],maxima={key:float(v[j]) for key,v in peaks.items()}))
 summary={}
 for level in range(5):
  rows=[r for r in records if r['level']==level]
  summary[str(level)]=dict(ik_pass=len(rows),physical_pass=sum(not r['failed'] for r in rows),failure_counts={key:sum(key in r['failed'] for r in rows) for key in violations})
 report=dict(kind='Replay of original Torque fixed-table proposal qualification; no policy actions',object_write_attempts=0,gate_window='last three of ten 50-Hz ticks',summary=summary,records=records)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print('GATE_AUDIT',json.dumps(summary),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
