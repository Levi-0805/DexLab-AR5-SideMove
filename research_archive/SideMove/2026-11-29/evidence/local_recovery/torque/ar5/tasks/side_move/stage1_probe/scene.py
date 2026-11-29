"""Native PhysX scene for independent skills; one batched contact-point sensor."""
import json
import torch
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from ar5 import ROOT
from ar5.robot_profile import LAB, JOINTS, ACTIVE, USD
from .logic import TABLE_CENTER, ARM_VELOCITY_LIMIT, HAND_VELOCITY_LIMIT

HAND_BODIES = ['base_link','Link0','Link1','Link13','Link14','Link2','Link22','Link23',
               'Link3','Link32','Link33','Link4','Link42','Link43','Link5','Link52','Link53']
ARM_BODIES = [f'{s}_{b}' for s in ('L','R') for b in
              [*[f'ar5_link{i}' for i in range(1,8)], 'ar5_flange','wrist_adapter']]
if LAB:
    import xml.etree.ElementTree as ET
    from ar5.lab_model import URDF, ARM_NAMES
    hand_names = [f'{s}_hand_{b}' for s in 'LR' for b in HAND_BODIES]
    ARM_BODIES = [link.get('name') for link in ET.parse(URDF).findall('link')
                  if link.find('collision') is not None and link.get('name') not in hand_names]


def build(num_envs, ready, device='cuda:0'):
    initial = dict(zip(ACTIVE, ready))
    for m in JOINTS['mimic_joints']:
        initial[m['name']] = initial[m['parent']]*m['mult']+m['offset']
    motor = {k:{j['name']:j[f] for j in JOINTS['active_joints']} for k,f in
             [('stiffness','kp'),('damping','kd'),('effort_limit_sim','effort')]}
    motor['velocity_limit_sim'] = {j['name']:HAND_VELOCITY_LIMIT if 'B06' in j['name'] else ARM_VELOCITY_LIMIT
                                  for j in JOINTS['active_joints']}
    hand_paths = [f'{{ENV_REGEX_NS}}/Robot/{s}_{"hand" if LAB else "B06"}_{b}' for s in ('L','R') for b in HAND_BODIES]
    arm_paths = [f'{{ENV_REGEX_NS}}/Robot/{b}' for b in ARM_BODIES]
    material = sim.RigidBodyMaterialCfg(static_friction=.35,dynamic_friction=.30,restitution=0.)
    actuators = {'motors':ImplicitActuatorCfg(joint_names_expr=ACTIVE,**motor)}
    if LAB:
        arms = [j for j in JOINTS['active_joints'] if j['name'] in ARM_NAMES]
        hands = [j for j in JOINTS['active_joints'] if j['name'] not in ARM_NAMES]
        actuators = dict(
            arms=ImplicitActuatorCfg(joint_names_expr=ARM_NAMES, stiffness=0., damping=0., friction=0.,
                dynamic_friction=0., viscous_friction=0.,
                effort_limit_sim={j['name']:j['effort'] for j in arms},
                velocity_limit_sim={j['name']:j['velocity'] for j in arms}),
            hands=ImplicitActuatorCfg(joint_names_expr=[j['name'] for j in hands],
                stiffness=6., damping=.20, effort_limit_sim=1., velocity_limit_sim=HAND_VELOCITY_LIMIT))
    @configclass
    class SceneCfg(InteractiveSceneCfg):
        robot = ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',
            spawn=sim.UsdFileCfg(usd_path=str(USD),
                activate_contact_sensors=True,
                articulation_props=sim.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial,joint_vel={'.*':0.}),
            actuators=actuators)
        box = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Box',
            spawn=sim.CuboidCfg(size=(.345,.64,.125),activate_contact_sensors=True,
                mass_props=sim.MassPropertiesCfg(mass=1.),
                rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                    solver_velocity_iteration_count=4,max_depenetration_velocity=.5),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                physics_material=material,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.63,.38,.17))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.30,.20,.6125)))
        table = RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Table',
            spawn=sim.CuboidCfg(size=(.65,.64,.20),activate_contact_sensors=True,
                rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                physics_material=material,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.38,.27,.17))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=TABLE_CENTER))
        box_contact = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Box',
            filter_prim_paths_expr=hand_paths+arm_paths+['{ENV_REGEX_NS}/Table'],
            update_period=0.,max_contact_data_count_per_prim=256)
        table_contact = ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Table',
            filter_prim_paths_expr=arm_paths+hand_paths,update_period=0.,max_contact_data_count_per_prim=128)
        ground = AssetBaseCfg(prim_path='/World/Ground',spawn=(sim.UsdFileCfg(
            usd_path=str(ROOT/'assets/dexgym_lab/dexgym/resources/floor.usda')) if LAB else sim.GroundPlaneCfg()))
        light = AssetBaseCfg(prim_path='/World/Light',spawn=sim.DomeLightCfg(intensity=2200,color=(.85,.9,1.)))
    cfg = SceneCfg(num_envs=num_envs,env_spacing=3.,replicate_physics=True)
    context = sim.SimulationContext(sim.SimulationCfg(dt=.001 if LAB else 1/300,render_interval=20 if LAB else 6,device=device,
        physx=sim.PhysxCfg(gpu_max_rigid_contact_count=2**21,gpu_max_rigid_patch_count=2**19)))
    scene = InteractiveScene(cfg)
    context.reset()
    scene.reset()
    return context, scene


def contact_points(sensor, num_envs, physics_dt):
    """Return true world contact points and normal forces ON the box.

    The PhysX view pools contact data. count/start are per environment/filter;
    gather those spans, then match the force sign to the filtered force matrix.
    No proximity-based surrogate is used to claim bottom support.
    """
    magnitude, points, normals, _, count, start = sensor.contact_physx_view.get_contact_data(dt=physics_dt)
    filters = sensor.data.force_matrix_w.shape[2]
    count = count.reshape(num_envs, filters)
    start = start.reshape_as(count).long()
    # Preserve all reported contacts, including larger contact manifolds.
    # This only expands the readback tensor, not PhysX or sensor capacity.
    width = max(16, int(count.max().item())) if count.numel() else 16
    shape = (num_envs, filters, width, 3)
    if not len(points):
        return torch.zeros(shape,device=count.device),torch.zeros(shape,device=count.device)
    col = torch.arange(width,device=points.device)[None,None]
    valid = col < count[...,None]
    index = (start[...,None]+col).clamp(0,len(points)-1)
    p = points[index]
    f = normals[index]*magnitude.reshape(-1)[index][...,None]
    f = torch.where(valid[...,None],f,0.)
    filtered = sensor.data.force_matrix_w[:,0]
    sign = torch.where((f.sum(2)*filtered).sum(-1)<0,-1.,1.)
    return p,f*sign[...,None,None]
