"""Measure/qualify Ultra reset and Push proposals under native fitted-model PD.

The source banks contain IK proposals, not new-model success evidence. All
objects are free during the rollout; pose writes occur only at reset.
"""
import argparse,json,os,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',type=Path,default=ROOT/'configs/SideMoveJointPPOUltraLab.json')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=256)
p.add_argument('--pilot',action='store_true')
p.add_argument('--controls',type=int,default=15)
p.add_argument('--gain-profile',choices=('candidate','warehouse','sidemove'))
p.add_argument('--preload',action='store_true')
p.add_argument('--holding-offset',action='store_true',help='Generate a raised, inward initial holding proposal; never move objects after reset')
p.add_argument('--holding-grid',action='store_true')
p.add_argument('--stage4-only',action='store_true')
p.add_argument('--hand-target-scale',type=float,default=.25)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import load_banks,setup_environment
 from ar5.tasks.side_move.joint.state import capture,STAGE_NAMES
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.stage2_probe.logic import initial_gate as open_gate
 from ar5.tasks.side_move.lift_probe.logic import initial_gate as lift_gate
 from ar5.tasks.side_move.joint.holding import gates as hold_gate
 torch.set_num_threads(4);torch.manual_seed(20261126)
 cfg=json.loads(a.config.read_text())
 if (a.holding_grid or a.stage4_only) and not a.pilot:raise ValueError('Grid/stage selection is pilot-only')
 if a.gain_profile:cfg['arm_gain_profile']=a.gain_profile
 payload,receipt=load_banks(ROOT/cfg['bank_path'])
 env,payload,original_names=setup_environment(cfg,payload,a.num_envs,a.device)
 b=env.base;ids=torch.arange(a.num_envs,device=a.device)
 a.output.mkdir(parents=True,exist_ok=True)
 rows=[];physical={}
 for split in ('seeds','holdout'):
  physical[split]=[]
  for stage in range(4):
   if a.stage4_only and stage!=3:continue
   pool=payload[split][stage];accepted=[];states=[]
   for start in range(0,len(pool),a.num_envs):
    n=min(a.num_envs,len(pool)-start);selected=ids[:n]
    ix=torch.arange(start,start+n)
    proposal=pool[ix].clone()
    proposal_valid=torch.ones(n,dtype=torch.bool,device=a.device)
    if a.holding_offset and stage==3:
     from ar5.tasks.side_move.joint.state import unpack,pack
     fields=unpack(proposal.to(a.device))
     fields['box'][:,2]+=.05;fields['box'][:,7:]=0;fields['qd'].zero_()
     for side,kin in enumerate(b.arms):
      joint_ids=b.arm_ids[side*7:(side+1)*7]
      action_ids=b.arm_columns[side*7:(side+1)*7]
      for field,columns in (('q',joint_ids),('target',action_ids)):
       q=fields[field][:,columns];T,_=kin.fk_jac(q)
       pos=T[:,:3,3].clone();pos[:,2]+=.05
       offset=(.010+.005*(torch.arange(n,device=a.device)%4) if side==0 else .005*(torch.arange(n,device=a.device)//4%4)) if a.holding_grid else (.010 if side==0 else .005)
       pos[:,1]+=(-1 if side==0 else 1)*offset
       rotation=T[:,:3,:3]
       if False:  # The current grid varies inward translation only.
        angle=(torch.arange(n,device=a.device)%4-1.5)*.2
        Rx=torch.eye(3,device=a.device).expand(n,3,3).clone()
        Rx[:,1,1]=Rx[:,2,2]=angle.cos();Rx[:,1,2]=-angle.sin();Rx[:,2,1]=angle.sin()
        rotation=Rx@rotation
       solved,error=kin.solve(q,pos,rotation,iterations=60)
       actual,_=kin.fk_jac(solved)
       proposal_valid &= (error<.002)&((actual[:,:3,:3]-rotation).square().sum((1,2)).sqrt()<.04)
       fields[field][:,columns]=solved
     proposal=pack(fields).cpu()
    env.restore(proposal,selected,torch.full_like(selected,stage))
    measured=b.robot.data.joint_pos[selected][:,b.hand_ids]
    columns=torch.tensor(b.hand_columns,device=a.device)
    target=b.targets[selected[:,None],columns]
    b.targets[selected[:,None],columns]=measured+a.hand_target_scale*(target-measured)
    if a.preload:
     # One-time initial PD reference estimate. No additional runtime gravity
     # feedforward or object forces are introduced.
     from ar5.lab_control import BareArmGravity
     import xml.etree.ElementTree as ET
     model=ET.parse(b.lab.urdf).getroot();joints={j.get('name'):j for j in model.findall('joint')}
     gravity=BareArmGravity(model,joints,device=a.device,dtype=torch.float32)
     q=b.robot.data.joint_pos[:,b.arm_ids]
     preload=b.robot.root_physx_view.get_gravity_compensation_forces()[:,b.arm_ids]-gravity(q)
     if stage>=2:
      for side,kin in enumerate(b.arms):
       sl=slice(side*7,(side+1)*7);T,J=kin.fk_jac(q[:,sl])
       contact=b.box.data.root_pos_w-b.scene.env_origins;contact=contact.clone()
       contact[:,1]+=.32 if side==0 else -.32;contact[:,2]-=.0625
       force=torch.zeros_like(contact);force[:,2]=b.mass*9.81*(.5 if stage==3 else .15)
       force[:,1]=(-1 if side==0 else 1)*2
       moment=torch.linalg.cross(contact-T[:,:3,3],force)
       preload[:,sl]+=(J.transpose(1,2)@torch.cat((force,moment),-1)[:,:,None]).squeeze(-1)
     ref=(q+preload/b.servo.kp).clamp(q-.12,q+.12).clamp(b.servo.low,b.servo.high)
     b.targets[selected[:,None],torch.tensor(b.arm_columns,device=a.device)]=ref[selected]
     b.servo.reference[selected]=ref[selected]
    original,attempts=guards(env)
    ok=proposal_valid.clone()
    for tick in range(a.controls):
     b.physics();s=env.state()
     if tick>=a.controls-3:
      safe=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)
      gate=(safe&(s['platform_load']>.5*s['weight'])&(s['speed']<.15) if stage==0 else
            open_gate(s) if stage==1 else lift_gate(s,3) if stage==2 else hold_gate(s)[0]&hold_gate(s)[1])
      ok &= gate[:n]
    unguard(env,original);assert not attempts
    accepted.append(ok.cpu());states.append(capture(b,selected))
    row=dict(split=split,stage=stage+1,attempted=start+n,accepted=int(torch.cat(accepted).sum()),
      median={key:float(s[key][:n].median()) for key in ('body_force','arm_table_force','speed','spin','tilt','clearance','left_gap','platform_load')},
      bottom=s['bottom_load'][:n].median(0).values.tolist(),side=s['side_support_load'][:n].median(0).values.tolist())
    rows.append(row);print('NATIVE_QUALIFY',json.dumps(row),flush=True)
    if stage==3:
     forces=b.scene['box_contact'].data.force_matrix_w[:,0,34:-1].norm(dim=-1)
     print('ARM_CONTACTS',json.dumps(dict(zip(b.lab.arm_bodies,forces[:n].median(0).values.tolist()))),flush=True)
     if a.holding_grid:
      for combo in range(16):
       mask=torch.arange(n,device=a.device)%16==combo
       print('HOLD_GRID',combo,int(ok[mask].sum()),int(mask.sum()),flush=True)
    (a.output/'qualification.json').write_text(json.dumps(rows,indent=2)+'\n')
    if a.pilot:break
   physical[split].append(dict(valid=torch.cat(accepted),states=torch.cat(states)))
  if a.pilot:break
 torch.save(physical,a.output/'measured.pt')
 if not a.pilot:
  raise RuntimeError('Measurement complete; inspect every phase and qualify Push curriculum before publishing training inputs')
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
