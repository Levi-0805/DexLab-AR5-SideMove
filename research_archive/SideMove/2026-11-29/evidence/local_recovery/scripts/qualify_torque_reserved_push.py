"""Physically qualify unused Push initial proposals without consulting any policy.
Exactly the original lab bank stage0 qualification and offline static preload.
"""
import argparse,sys,os,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--proposals',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.state import unpack,capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.robot_profile import lab_ready
 from ar5.lab_control import LAG_LIMIT
 torch.set_num_threads(4);torch.manual_seed(20261125);env=JointEnv(a.num_envs,a.device,20261125,holding_ready=lab_ready(3));b=env.base;ids=torch.arange(a.num_envs,device=a.device);data=torch.load(a.proposals,map_location='cpu',weights_only=False);old=torch.load(a.root/'assets/reset_banks/SideMoveLabTorque-v1.pt',map_location='cpu',weights_only=False);assert data['source_sha256']==old['provenance']['source_sha256'];assert not torch.isin(data['source_indices'],old['provenance']['source_indices']['holdout'][0]).any();reorder=[data['joint_names'].index(n)for n in b.robot.joint_names];pieces=[];sources=[];rows=[]
 with torch.no_grad():
  for start in range(0,len(data['states']),a.num_envs):
   take=torch.arange(start,min(start+a.num_envs,len(data['states'])));n=len(take);repeat=torch.arange(a.num_envs)%n;states=unpack(data['states'][take[repeat]]);states['q']=states['q'][:,reorder];states['qd']=states['qd'][:,reorder];b.restore(states,ids);b.scene.write_data_to_sim();b.sim.forward();b.scene.update(b.physics_dt)
   servo=b.servo;q=b.robot.data.joint_pos[:,servo.ids];preload=b.robot.root_physx_view.get_gravity_compensation_forces()[:,servo.ids]-servo.gravity();reference=(q+preload/(servo.kp*servo.kp_factor)).clamp(q-LAG_LIMIT,q+LAG_LIMIT).clamp(servo.low,servo.high);b.targets[:,servo.action_ids]=reference;servo.reference[:]=reference;servo.tau[:]=(servo.kp*servo.kp_factor*(reference-q)).clamp(-servo.cap,servo.cap);env.enter(ids,torch.zeros_like(ids));original,attempted=guards(env);ok=torch.ones(a.num_envs,dtype=torch.bool,device=a.device)
   for tick in range(10):
    b.physics()
    if tick>=7:
     s=env.state();safe=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force']<3).all(-1)&(s['speed']<.15)&(s['spin']<1)&(s['tilt']<.4);ok&=safe&(s['platform_load']>.5*s['weight'])&(s['com_edge']<-.10)
   unguard(env,original);assert not attempted;ok&=torch.isfinite(b.robot.data.joint_pos).all(-1);valid=ids[(ids<n)&ok];pieces.append(capture(b,valid));sources.append(data['source_indices'][take[valid.cpu()]]);rows.append({'proposals':n,'qualified':len(valid),'object_write_attempts':len(attempted)})
   if sum(len(x)for x in pieces)>=256:break
 states=torch.cat(pieces)[:256];source=torch.cat(sources)[:256];assert len(states)==256 and len(source.unique())==256;assert not torch.isin(source,data['excluded_existing_holdout_indices']).any();a.output.parent.mkdir(parents=True,exist_ok=True);torch.save({'states':states,'source_indices':source,'physically_validated':True,'joint_names':b.robot.joint_names,'qualification':'Original Torque Push proposal qualification:10 control ticks,last3 safe/table/COM checks; original offline bare-arm/gravity preload; no policy-dependent filtering','object_write_attempts':0,'proposal_sha256':hashlib.sha256(a.proposals.read_bytes()).hexdigest(),'excluded_original64':data['excluded_existing_holdout_indices']},a.output);a.output.with_suffix('.json').write_text(json.dumps({'qualified':256,'source_indices':source.tolist(),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'batches':rows,'policy_not_evaluated':True},indent=2));print('RESERVED_PUSH_QUALIFIED',256,flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
