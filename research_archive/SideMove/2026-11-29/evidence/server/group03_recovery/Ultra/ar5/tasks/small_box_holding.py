"""AR5/B06 port of precision-hold-v4; only this task is registered."""
import json
import math
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_euler_xyz, quat_mul
from ar5 import ROOT
from ar5.control import absolute_targets, gravity_feedforward
from ar5.observations import pack_observation, rotation6d
from .contract import carry_gate, hold_requirement_steps, update_hold
from .reward_shaping import carry_terms, hold_potential_delta

LAYOUT = json.loads((ROOT / 'configs/SmallBoxHolding.json').read_text())
JOINTS = json.loads((ROOT / 'assets/AR5/joint_config.json').read_text())
ACTIVE = [j['name'] for j in JOINTS['active_joints']]
HAND_BODIES = ['base_link', 'Link0', 'Link1', 'Link13', 'Link14', 'Link2', 'Link22', 'Link23',
               'Link3', 'Link32', 'Link33', 'Link4', 'Link42', 'Link43', 'Link5', 'Link52', 'Link53']

@configclass
class SmallBoxHoldingCfg(DirectRLEnvCfg):
    decimation = 6
    episode_length_s = 10.
    is_finite_horizon = True
    action_space = 26
    observation_space = 150
    state_space = 172
    sim = sim.SimulationCfg(dt=1/300, render_interval=6,
        physx=sim.PhysxCfg(gpu_max_rigid_contact_count=2**21, gpu_max_rigid_patch_count=2**19))
    scene = InteractiveSceneCfg(num_envs=1024, env_spacing=2.2, replicate_physics=True)
    dr_enabled = True
    required_hold_s = .5
    gamma = .99 ** (30/50)
    seed = 20261109

class SmallBoxHolding(DirectRLEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.ids = self.robot.find_joints(ACTIVE, preserve_order=True)[0]
        self.palm_ids = [self.robot.find_bodies(f'{side}_B06_base_link')[0][0] for side in ['L', 'R']]
        self.scale = torch.tensor(LAYOUT['action_scale'], device=self.device)
        self.ready = torch.tensor([LAYOUT['ready'][n] for n in ACTIVE], device=self.device)
        self.limits = self.robot.data.joint_pos_limits[0, self.ids]
        self.goal = torch.tensor(LAYOUT['goal_center_m'], device=self.device).expand(self.num_envs, -1)
        self.half = torch.tensor(LAYOUT['box_size_m'], device=self.device)/2
        self.actions = self.ready.div(self.scale).repeat(self.num_envs, 1)
        self.target = self.ready.repeat(self.num_envs, 1)
        self.previous_q = self.target.clone()
        self.hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.hold_delta = torch.zeros(self.num_envs, device=self.device)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.pose_bias = torch.zeros((self.num_envs, 3), device=self.device)
        self.rotation_bias = torch.zeros((self.num_envs, 4), device=self.device); self.rotation_bias[:, 0] = 1
        self.encoder_bias = torch.zeros((self.num_envs, 26), device=self.device)
        self.delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.pose_history = torch.zeros((4, self.num_envs, 7), device=self.device); self.pose_history[:, :, 3] = 1
        self.estimate = self.pose_history[0].clone()
        self.pose_age = torch.zeros(self.num_envs, device=self.device)
        self.valid = torch.ones(self.num_envs, device=self.device)
        self.tick = 0
        self.completed = []
        self.evaluating = False
        self.last_state = None
        self.sim.set_camera_view([1.8, -1.7, 1.5], [.25, 0, .65])

    def _setup_scene(self):
        ready = dict(LAYOUT['ready'])
        for m in JOINTS['mimic_joints']: ready[m['name']] = ready[m['parent']]*m['mult']+m['offset']
        motor = {key: {j['name']: j[field] for j in JOINTS['active_joints']}
                 for key, field in [('stiffness','kp'), ('damping','kd'), ('effort_limit_sim','effort')]}
        motor['velocity_limit_sim'] = {j['name']: (2.5 if 'B06' in j['name'] else 1.5)
                                       for j in JOINTS['active_joints']}
        self.robot = Articulation(ArticulationCfg(prim_path='/World/envs/env_.*/Robot',
            spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/AR5/usd/ar5_b06_full.usd'),
                activate_contact_sensors=True,
                articulation_props=sim.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                    solver_position_iteration_count=16, solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=ready, joint_vel={'.*': 0.}),
            actuators={'motors': ImplicitActuatorCfg(joint_names_expr=ACTIVE, **motor)}))
        material = sim.RigidBodyMaterialCfg(static_friction=.8, dynamic_friction=.8, restitution=0.)
        self.box = RigidObject(RigidObjectCfg(prim_path='/World/envs/env_.*/Box',
            spawn=sim.CuboidCfg(size=tuple(LAYOUT['box_size_m']),
                rigid_props=sim.RigidBodyPropertiesCfg(solver_position_iteration_count=16,
                    solver_velocity_iteration_count=4, max_depenetration_velocity=.5),
                mass_props=sim.MassPropertiesCfg(mass=.2), activate_contact_sensors=True,
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                physics_material=material, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.12,.6,.24))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(LAYOUT['box_center_m']))))
        self.table = RigidObject(RigidObjectCfg(prim_path='/World/envs/env_.*/Table',
            spawn=sim.CuboidCfg(size=(.70, 1., .04), activate_contact_sensors=True,
                rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                physics_material=material, visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.38,.30,.22))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.55, 0, LAYOUT['table_top_m']-.02))))
        filters = [f'/World/envs/env_.*/Robot/{side}_B06_{body}' for side in ['L','R'] for body in HAND_BODIES]
        filters.append('/World/envs/env_.*/Table')
        self.box_contact = ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_.*/Box',
            filter_prim_paths_expr=filters, update_period=0.))
        table_filters = filters[:-1] + [f'/World/envs/env_.*/Robot/{side}_{part}'
            for side in ['L','R'] for part in [*[f'ar5_link{i}' for i in range(1,8)],'ar5_flange','wrist_adapter']]
        self.table_contact = ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_.*/Table',
            filter_prim_paths_expr=table_filters, update_period=0.))
        self.scene.clone_environments(copy_from_source=False)
        if self.device == 'cpu': self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations['robot'] = self.robot
        self.scene.rigid_objects.update(box=self.box, table=self.table)
        self.scene.sensors.update(box_contact=self.box_contact, table_contact=self.table_contact)
        sim.GroundPlaneCfg().func('/World/Ground', sim.GroundPlaneCfg())
        light = sim.DomeLightCfg(intensity=2200, color=(.85,.9,1.))
        light.func('/World/Light', light)

    def _pre_physics_step(self, actions):
        self.actions = actions.clone()
        self.target = absolute_targets(actions, self.scale, self.limits)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.target, joint_ids=self.ids)
        gravity = self.robot.root_physx_view.get_gravity_compensation_forces()
        self.robot.set_joint_effort_target(gravity_feedforward(gravity, self.robot.joint_names, self.ids, JOINTS['mimic_joints']))

    def state(self):
        pos = self.box.data.root_pos_w - self.scene.env_origins
        rotation = matrix_from_quat(self.box.data.root_quat_w)
        clearance = pos[:, 2] - (rotation[:, 2, :].abs()*self.half).sum(-1) - LAYOUT['table_top_m']
        vectors = self.box_contact.data.force_matrix_w[:, 0, :34]
        forces = torch.stack([vectors[:, :17].norm(dim=-1).sum(-1), vectors[:, 17:].norm(dim=-1).sum(-1)], -1)
        distance = []
        for palm, sign in zip(self.palm_ids, [1,-1]):
            # Palm center and matching box-side point, both tied to their geometry.
            local = pos.new_tensor([0, -.012, .075]).expand(self.num_envs,-1)
            p = self.robot.data.body_pos_w[:, palm] + quat_apply(self.robot.data.body_quat_w[:, palm], local)
            offset = pos.new_tensor([-.05, sign*(.255/2+.012), .0175]).expand(self.num_envs,-1)
            contact = self.box.data.root_pos_w + quat_apply(self.box.data.root_quat_w, offset)
            distance.append((p-contact).norm(dim=-1))
        table_force = self.table_contact.data.force_matrix_w.norm(dim=-1).flatten(1).amax(-1)
        return dict(clearance=clearance, goal_error=(pos-self.goal).norm(dim=-1),
            speed=self.box.data.root_lin_vel_w.norm(dim=-1), angular_speed=self.box.data.root_ang_vel_w.norm(dim=-1),
            orientation_error=2*torch.acos(self.box.data.root_quat_w[:,0].abs().clamp(0,1)),
            forces=forces, bilateral=(forces>.2).all(-1), distances=torch.stack(distance,-1), table_force=table_force)

    def _get_dones(self):
        self.last_state = self.state()
        s = self.last_state
        gate = carry_gate(*(s[k] for k in ('bilateral','clearance','goal_error','orientation_error','speed','angular_speed','table_force')))
        previous = self.hold.clone()
        self.hold = update_hold(previous, gate)
        required = hold_requirement_steps(self.cfg.required_hold_s, self.step_dt)
        self.success = self.hold >= required
        timeout = self.episode_length_buf >= self.max_episode_length
        self.hold_delta = hold_potential_delta(previous, self.hold, required, self.cfg.gamma, self.success | timeout)
        return self.success.clone(), timeout

    def _get_rewards(self):
        s = self.last_state
        terms = carry_terms(s, 'precision-hold-v4')
        # Match the upstream discounted reward per physical second at 50Hz.
        rate = (1-self.cfg.gamma)/(1-.99)
        reward = (torch.exp(-s['distances']/.07).sum(-1) + 2*terms['contact'] + 5*terms['lift']
            + 20*terms['goal'] + 4*terms['orientation'] + 15*terms['stable']
            - 5*(s['table_force']/5).clamp(0,1))*rate
        reward = reward + 300*self.hold_delta + 5000*self.success.float()
        self.episode_return += reward
        self.extras['metrics'] = {key: float(s[key].float().mean()) for key in
            ['clearance','goal_error','speed','angular_speed','bilateral','table_force']}
        return reward

    def _get_observations(self):
        q = self.robot.data.joint_pos[:, self.ids] + self.encoder_bias
        pose = self.box.data.root_state_w[:, :7].clone(); pose[:, :3] -= self.scene.env_origins
        if self.cfg.dr_enabled:
            q = q + torch.randn_like(q)*math.radians(.05)
            pose[:, :3] += self.pose_bias + torch.randn_like(pose[:, :3])*.006
            noise = quat_from_euler_xyz(*(torch.randn((self.num_envs,3),device=self.device)*math.radians(3)).unbind(-1))
            pose[:, 3:7] = quat_mul(noise, quat_mul(self.rotation_bias, pose[:, 3:7]))
        self.pose_history[self.tick%4] = pose
        delayed = self.pose_history[(self.tick-self.delay)%4, torch.arange(self.num_envs, device=self.device)]
        valid = torch.rand(self.num_envs, device=self.device) >= (.05 if self.cfg.dr_enabled else 0.)
        self.estimate[valid] = delayed[valid]
        self.pose_age = torch.where(valid, self.delay*self.step_dt, self.pose_age+self.step_dt)
        self.valid = valid.float()
        goal_q = pose.new_tensor([1,0,0,0]).expand(self.num_envs,-1)
        public = pack_observation(q, self.previous_q, self.target, self.target, self.actions,
            self.estimate[:, :3], self.estimate[:, 3:7], self.goal, goal_q, self.pose_age, self.valid)
        s = self.state()
        private = torch.cat(((pose[:, :3]-self.pose_bias if self.cfg.dr_enabled else pose[:, :3])-self.goal,
            rotation6d(self.box.data.root_quat_w), self.box.data.root_lin_vel_w, self.box.data.root_ang_vel_w,
            s['clearance'][:,None], s['forces']/50, s['table_force'][:,None]/5,
            (self.hold / hold_requirement_steps(self.cfg.required_hold_s,self.step_dt))[:,None],
            (1-self.episode_length_buf/self.max_episode_length)[:,None],
            pose.new_full((self.num_envs,1), self.cfg.required_hold_s/3)), -1)
        # True simulator position belongs exclusively to the critic.
        private[:, :3] = self.box.data.root_pos_w-self.scene.env_origins-self.goal
        self.previous_q = q.clone(); self.tick += 1
        return {'policy': public, 'critic': torch.cat((public, private),-1)}

    def _reset_idx(self, ids):
        if hasattr(self, 'episode_return'):
            for i in ids.tolist():
                if self.episode_length_buf[i] > 0:
                    self.completed.append(dict(success=bool(self.success[i]),
                        length=int(self.episode_length_buf[i]), reward=float(self.episode_return[i]),
                        hold_s=self.cfg.required_hold_s))
        super()._reset_idx(ids)
        if not hasattr(self, 'hold'): return
        self.robot.reset(ids); self.box.reset(ids)
        q = self.robot.data.default_joint_pos[ids].clone()
        n = len(ids); dev = self.device
        if self.cfg.dr_enabled:
            self.encoder_bias[ids] = torch.empty((n,26), device=dev).uniform_(-math.radians(.2),math.radians(.2))
        else: self.encoder_bias[ids] = 0
        q[:,self.ids] = self.ready-self.encoder_bias[ids]
        for m in JOINTS['mimic_joints']:
            q[:,self.robot.joint_names.index(m['name'])] = q[:,self.robot.joint_names.index(m['parent'])]*m['mult']+m['offset']
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        self.target[ids] = q[:,self.ids]; self.actions[ids] = self.target[ids]/self.scale
        self.robot.set_joint_position_target(self.target[ids], joint_ids=self.ids, env_ids=ids)
        self.previous_q[ids] = self.ready
        pose = self.box.data.default_root_state[ids,:7].clone()
        if self.cfg.dr_enabled:
            pose[:,:2] += torch.empty((n,2),device=dev).uniform_(-.05,.05)
            rpy = (torch.rand((n,3),device=dev)*2-1)*pose.new_tensor([math.radians(5), math.radians(5),math.radians(15)])
            pose[:,3:7] = quat_from_euler_xyz(*rpy.unbind(-1))
            pose[:,2] = LAYOUT['table_top_m'] + (matrix_from_quat(pose[:,3:7])[:,2,:].abs()*self.half).sum(-1) + torch.rand(n,device=dev)*.02
        pose[:,:3] += self.scene.env_origins[ids]
        self.box.write_root_pose_to_sim(pose, env_ids=ids)
        self.box.write_root_velocity_to_sim(torch.zeros((n,6),device=dev), env_ids=ids)
        self._randomize_box(ids)
        self.pose_bias[ids] = torch.empty((n,3),device=dev).uniform_(-.02,.02) if self.cfg.dr_enabled else 0
        rpy = torch.empty((n,3),device=dev).uniform_(-math.radians(5),math.radians(5)) if self.cfg.dr_enabled else torch.zeros((n,3),device=dev)
        self.rotation_bias[ids] = quat_from_euler_xyz(*rpy.unbind(-1))
        # Closest available samples to upstream 0..66.7ms: 0,20,40,60ms.
        self.delay[ids] = torch.randint(0,4,(n,),device=dev) if self.cfg.dr_enabled else 0
        local = pose.clone(); local[:,:3] -= self.scene.env_origins[ids]
        local[:,:3] += self.pose_bias[ids]; local[:,3:7] = quat_mul(self.rotation_bias[ids],local[:,3:7])
        self.pose_history[:,ids] = local; self.estimate[ids] = local; self.pose_age[ids] = 0
        self.hold[ids] = 0; self.hold_delta[ids] = 0; self.episode_return[ids] = 0

    def _randomize_box(self, ids):
        cpu = ids.cpu(); n = len(ids)
        masses = self.box.root_physx_view.get_masses()
        masses[cpu] = torch.empty((n,1)).uniform_(.16,.24) if self.cfg.dr_enabled else .2
        self.box.root_physx_view.set_masses(masses,cpu)
        inertia = self.box.root_physx_view.get_inertias(); inertia[cpu] = 0
        sx,sy,sz = LAYOUT['box_size_m']
        for k,v in [(0,sy*sy+sz*sz),(4,sx*sx+sz*sz),(8,sx*sx+sy*sy)]: inertia[cpu,k] = masses[cpu,0]*v/12
        self.box.root_physx_view.set_inertias(inertia,cpu)
        material = self.box.root_physx_view.get_material_properties()
        friction = torch.empty((n,1)).uniform_(.65,.95) if self.cfg.dr_enabled else torch.full((n,1),.8)
        material[cpu,:,0] = friction; material[cpu,:,1] = friction; material[cpu,:,2] = 0
        self.box.root_physx_view.set_material_properties(material,cpu)
