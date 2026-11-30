"""Reference-only native PhysX scene. No policy, reward, or trajectory resets."""
from pathlib import Path
import json
from types import SimpleNamespace
import torch
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg,RigidObjectCfg,AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat
from ar5 import ROOT
from ar5.reference.kinematics import TensorArm
from ar5.control import gravity_feedforward
JOINTS=json.loads((ROOT/'assets/AR5/joint_config.json').read_text());ACTIVE=[j['name'] for j in JOINTS['active_joints']]
BODY=['base_link','Link0','Link1','Link13','Link14','Link2','Link22','Link23','Link3','Link32','Link33','Link4','Link42','Link43','Link5','Link52','Link53']

def arm(side,device):
 spec=json.loads((ROOT/'configs/SidePivotKinematics.json').read_text());names=[f'{side}_joint{i}' for i in range(1,8)];ch=[];lo=[];hi=[]
 for j in spec['arms'][side]:
  ix=names.index(j['name']) if j['name'] in names else None;ch.append((j['T'],ix,j['axis'] if ix is not None else None,j['name']))
  if ix is not None:lo.append(j['limits'][0]);hi.append(j['limits'][1])
 return TensorArm(SimpleNamespace(chain=ch,lo=lo,hi=hi),device)

class Hand:
 def __init__(self,robot,ids,device):
  self.robot,self.ids=robot,ids;self.lower=robot.data.joint_pos_limits[0,ids,0];self.upper=robot.data.joint_pos_limits[0,ids,1];self.reference=robot.data.joint_pos[:,ids].clone()
 def command(self,q):
  self.reference+=torch.clamp(q-self.reference,-.05,.05);self.robot.set_joint_position_target(self.reference,joint_ids=self.ids)
 def effort(self,*args):return torch.zeros_like(self.reference)

def build(configs):
 n=len(configs);ready={}
 for side in ['L','R']:
  ready.update({f'{side}_joint{i+1}':configs[0]['ready'][side][i] for i in range(7)})
  ready.update({f'{side}_B06_Joint{i}':.05 for i in range(6)})
 for m in JOINTS['mimic_joints']:ready[m['name']]=ready[m['parent']]*m['mult']+m['offset']
 motor={k:{j['name']:j[field] for j in JOINTS['active_joints']} for k,field in [('stiffness','kp'),('damping','kd'),('effort_limit_sim','effort')]};motor['velocity_limit_sim']={j['name']:2.5 if 'B06' in j['name'] else 1.5 for j in JOINTS['active_joints']}
 @configclass
 class SceneCfg(InteractiveSceneCfg):
  robot=ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/AR5/usd/ar5_b06_full.usd'),activate_contact_sensors=True,articulation_props=sim.ArticulationRootPropertiesCfg(enabled_self_collisions=False,solver_position_iteration_count=16,solver_velocity_iteration_count=4)),init_state=ArticulationCfg.InitialStateCfg(joint_pos=ready,joint_vel={'.*':0.}),actuators={'motors':ImplicitActuatorCfg(joint_names_expr=ACTIVE,**motor)})
  object_0=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Box',spawn=sim.CuboidCfg(size=(.345,.64,.125),mass_props=sim.MassPropertiesCfg(mass=1.),activate_contact_sensors=True,rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,solver_velocity_iteration_count=4,max_depenetration_velocity=.5),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),physics_material=sim.RigidBodyMaterialCfg(static_friction=.35,dynamic_friction=.30,restitution=0.),visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.63,.38,.17))),init_state=RigidObjectCfg.InitialStateCfg(pos=(.30,.20,.6125)))
  table=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Table',spawn=sim.CuboidCfg(size=(.65,.64,.20),activate_contact_sensors=True,rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),physics_material=sim.RigidBodyMaterialCfg(static_friction=.35,dynamic_friction=.30,restitution=0.),visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.38,.27,.17))),init_state=RigidObjectCfg.InitialStateCfg(pos=(.4525,.20,.45)))
  ground=AssetBaseCfg(prim_path='/World/Ground',spawn=sim.GroundPlaneCfg())
  light=AssetBaseCfg(prim_path='/World/Light',spawn=sim.DomeLightCfg(intensity=2200,color=(.85,.9,1.)))
 cfg=SceneCfg(num_envs=n,env_spacing=3.,replicate_physics=True)
 for side in ['L','R']:
  for name in BODY:
   setattr(cfg,f'contact_{side}_{name}',ContactSensorCfg(prim_path=f'{{ENV_REGEX_NS}}/Robot/{side}_B06_{name}',filter_prim_paths_expr=['{ENV_REGEX_NS}/Box'],update_period=0.,max_contact_data_count_per_prim=32))
 cfg.box_table=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Box',filter_prim_paths_expr=['{ENV_REGEX_NS}/Table'],update_period=0.)
 arms=[f'{{ENV_REGEX_NS}}/Robot/{s}_ar5_link{i}' for s in ['L','R'] for i in range(1,8)]
 cfg.box_arm=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Box',filter_prim_paths_expr=arms,update_period=0.)
 cfg.table_arm=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Table',filter_prim_paths_expr=arms,update_period=0.)
 context=sim.SimulationContext(sim.SimulationCfg(dt=1/300,render_interval=6,device='cuda:0',physx=sim.PhysxCfg(gpu_max_rigid_contact_count=2**21,gpu_max_rigid_patch_count=2**19)))
 scene=InteractiveScene(cfg);context.reset();scene.reset();u=SimpleNamespace(scene=scene,sim=context,device=scene.device,num_envs=n,physics_dt=1/300,common_step_counter=0,_sim_step_counter=0,episode_length_buf=torch.zeros(n,device=scene.device),_identified_indices={},_side_sensors={},_finger_sensors={})
 u._heavy_scene={};u._o55_start_z=torch.zeros(n,device=u.device)
 robot=scene['robot'];allids=robot.find_joints(ACTIVE,preserve_order=True)[0];u.allids=allids
 for side,tag in [('right','R'),('left','L')]:
  js=robot.find_joints([f'{tag}_joint{i}' for i in range(1,8)]+[f'{tag}_B06_Joint{i}' for i in range(6)],preserve_order=True)[0]
  u._identified_indices[side]=(js,robot.find_bodies(f'{tag}_B06_base_link')[0][0]);u._side_sensors[side]=[scene[f'contact_{tag}_base_link']];u._finger_sensors[side]=[[scene[f'contact_{tag}_Link{k}{suffix}'] for suffix in ['','2','3']] for k in range(2,6)]
 u.hand={s:Hand(robot,u._identified_indices[s][0][7:],u.device) for s in ['right','left']}
 def compensate():
  g=robot.root_physx_view.get_gravity_compensation_forces();robot.set_joint_effort_target(gravity_feedforward(g,robot.joint_names,allids,JOINTS['mimic_joints']))
 u.compensate=compensate
 def read():return state(u)
 u.state=read;u._invalid_physics=lambda:~torch.isfinite(robot.data.joint_pos).all(-1)|~torch.isfinite(scene['object_0'].data.root_state_w).all(-1)
 u.close=lambda:None
 return u

def individual(sensor,dt,n):
 magnitude,points,normals,_,count,start=sensor.contact_physx_view.get_contact_data(dt=dt);count=count.reshape(n);start=start.reshape(n).long();width=sensor.cfg.max_contact_data_count_per_prim
 assert not (count>width).any(),'Contact-point capacity exceeded'
 if not len(points):return torch.zeros(n,width,3,device=start.device),torch.zeros(n,width,3,device=start.device)
 col=torch.arange(width,device=points.device)[None];valid=col<count[:,None];ix=(start[:,None]+col).clamp(0,len(points)-1);p=points[ix];f=normals[ix]*magnitude.reshape(-1)[ix,None];f=torch.where(valid[...,None],f,0.);filtered=sensor.data.force_matrix_w.reshape(n,3);sign=torch.where((f.sum(1)*filtered).sum(-1)<0,-1.,1.);return p,-f*sign[:,None,None]

def state(u):
 box=u.scene['object_0'];pos=box.data.root_pos_w-u.scene.env_origins;R=matrix_from_quat(box.data.root_quat_w);h=u._heavy_scene['height'];loads=[];support=[];counts=[];palms=[];contacts=[]
 for side,sign in [('right',-1),('left',1)]:
  finger_load=[];weighted=[];xs=[];raw=[]
  for group in u._finger_sensors[side]:
   fs=[]
   for sensor in group:
    p,f=individual(sensor,u.physics_dt,u.num_envs);local=(p-u.scene.env_origins[:,None]-pos[:,None])@R;fl=f@R
    mask=(local[:,:,2]+.0625).abs()<.014;mask&=(local[:,:,0].abs()<.1725+.012)&(local[:,:,1].abs()<.32+.012)&(fl[:,:,2]>.25*f.norm(dim=-1))
    w=torch.where(mask,f[:,:,2].clamp_min(0),0.);fs.append(w.sum(-1));weighted.append((w*local[:,:,0]).sum(-1));xs.append(w.sum(-1));raw.append((p,f,mask))
   finger_load.append(torch.stack(fs,-1).sum(-1))
  fl=torch.stack(finger_load,-1);load=fl.sum(-1);loads.append(load);counts.append((fl>.05).sum(-1));support.append(torch.stack(weighted,-1).sum(-1)/load.clamp_min(.001))
  p,f=individual(u._side_sensors[side][0],u.physics_dt,u.num_envs);local=(p-u.scene.env_origins[:,None]-pos[:,None])@R;force=f@R;normal=(-sign*force[:,:,1]).clamp_min(0);valid=((local[:,:,1]-sign*.32).abs()<.015)&(local[:,:,2].abs()<.0625+.012)&(normal>.5*f.norm(dim=-1));palms.append(torch.where(valid,normal,0).sum(-1))
 table=u.scene['box_table'].data.force_matrix_w[:,0].sum(1)[:,2].clamp_min(0);bad=u.scene['box_arm'].data.force_matrix_w.norm(dim=-1).flatten(1).sum(-1);badtable=u.scene['table_arm'].data.force_matrix_w.norm(dim=-1).flatten(1).sum(-1)
 return dict(bottom_load=torch.stack(loads,-1),support_x=torch.stack(support,-1),finger_count=torch.stack(counts,-1),palm_load=torch.stack(palms,-1),platform_load=table,body_force=bad,arm_table_force=badtable,clearance=pos[:,2]-(R[:,2,:].abs()*pos.new_tensor([.1725,.32,.0625])).sum(-1)-h,tilt=torch.acos(R[:,2,2].clamp(-1,1)),speed=box.data.root_lin_vel_w.norm(dim=-1),spin=box.data.root_ang_vel_w.norm(dim=-1),weight=pos.new_full((u.num_envs,),9.81))
