"""Isolated stage1 vector environment. Box state is written only during reset.

Three-stage geometry/one-hot contracts are shared, but this first experiment
does not run LHTB, multi-stage sampling, endpoint replacement or a skill chain.
"""
import json
from types import SimpleNamespace
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz
from ar5 import ROOT
from ar5.control import absolute_targets, gravity_feedforward
from ar5.reference.kinematics import TensorArm
from .scene import build, contact_points, JOINTS, ACTIVE, ARM_BODIES, HAND_BODIES
from . import logic

READY = [2.66745090,-.70462883,-1.42793381,1.57441175,-.69786531,.09183970,-.35835242,
         .052,.0222,.30,.30,.30,.30,
         -.04877327,1.12055910,-.80713570,1.89792085,1.24734724,-.80488950,-.04470383,
         .052,.0222,.55,.55,.55,.55]


def arm(tag, device):
    spec = json.loads((ROOT/'configs/SidePivotKinematics.json').read_text())
    names = [f'{tag}_joint{i}' for i in range(1,8)]
    chain, lower, upper = [], [], []
    for j in spec['arms'][tag]:
        index = names.index(j['name']) if j['name'] in names else None
        chain.append((j['T'],index,j['axis'] if index is not None else None,j['name']))
        if index is not None:
            lower.append(j['limits'][0]); upper.append(j['limits'][1])
    return TensorArm(SimpleNamespace(chain=chain,lo=lower,hi=upper),device)


class Stage1Env:
    def __init__(self, num_envs=256, device='cuda:0', seed=20261109, bank=None,
                 episode_seconds=12., dr=True, reward_version='v7', arm_noise_mm=30., *, lab=None):
        self.num_envs, self.device, self.seed = num_envs, device, seed
        self.lab = lab
        self.step_dt = .02
        self.physics_dt = 1/300 if lab is None else lab.physics_dt
        self.max_steps = round(episode_seconds/self.step_dt)
        self.reward_version, self.dr_enabled = reward_version, dr
        if reward_version not in ('v3','v4','v6','v7'):
            raise ValueError('This environment uses the raised, table-free V3 fixture; use a frozen source for earlier fixtures')
        self.arm_noise_mm = arm_noise_mm
        self.ready = torch.as_tensor(READY if lab is None else lab.stage_ready[0], device=device)
        self.sim,self.scene = build(num_envs,self.ready.tolist(),device,lab=lab)
        self.robot,self.box,self.table = self.scene['robot'],self.scene['box'],self.scene['table']
        if lab is not None:lab.configure_gravity(self.robot)
        active = ACTIVE if lab is None else lab.active_names
        palm_names = [f'{side}_B06_base_link' for side in ('L','R')] if lab is None else lab.palm_bodies
        self.ids = self.robot.find_joints(list(active),preserve_order=True)[0]
        self.palm_ids = self.robot.find_bodies(list(palm_names),preserve_order=True)[0]
        self.limits = self.robot.data.joint_pos_limits[0,self.ids]
        self.arms = [arm(side,device) for side in ('L','R')] if lab is None else lab.arms(device)
        self.mimics = JOINTS['mimic_joints'] if lab is None else lab.mimics
        self.arm_body_count = len(ARM_BODIES if lab is None else lab.arm_bodies)
        self.hand_body_count = len(HAND_BODIES)
        self.servo = None
        if lab is not None:
            self.arm_columns = [active.index(name) for name in lab.arm_names]
            self.hand_columns = [active.index(name) for name in lab.hand_names]
            self.arm_ids = [self.ids[index] for index in self.arm_columns]
            self.hand_ids = [self.ids[index] for index in self.hand_columns]
            self.servo = lab.servo(num_envs,device)
        self.scale,self.initial_std,self.levers = self.calibrate_actions()
        self.base_kp = self.robot.data.joint_stiffness[0].clone()
        self.base_kd = self.robot.data.joint_damping[0].clone()
        self.mass = torch.ones(num_envs,device=device)
        self.friction = torch.full((num_envs,),.35,device=device)
        self.dr = torch.ones(num_envs,6,device=device)
        self.targets = self.ready.repeat(num_envs,1)
        self.actions = self.targets/self.scale
        self.age = torch.zeros(num_envs,dtype=torch.long,device=device)
        self.dwell = torch.zeros_like(self.age)
        self.had_push = torch.zeros(num_envs,dtype=torch.bool,device=device)
        self.had_receive = torch.zeros_like(self.had_push)
        self.progress = torch.zeros(num_envs,device=device)
        self.potential = torch.zeros(num_envs,device=device)
        self.episode_return = torch.zeros(num_envs,device=device)
        self.episode_max_progress = torch.zeros(num_envs,device=device)
        self.completed = []
        self.last_state,self.last_terms = None,None
        self.bank = bank
        self.bank_index = torch.zeros(num_envs,dtype=torch.long,device=device)
        self.sim.set_camera_view([1.9,-1.7,1.5],[.30,.05,.65])
        self.reset(seed)
        self.observation_dim = self.observation().shape[-1]

    def calibrate_actions(self):
        scales, sigmas, levers = [], [], []
        for i,kin in enumerate(self.arms):
            _,J = kin.fk_jac(self.ready[13*i:13*i+7][None])
            # Palm translation plus a 135mm fingertip lever, in metres/radian.
            lever = (J[0,:3].square().sum(0)+logic.FINGER_LEVER**2*J[0,3:].square().sum(0)).sqrt().clamp_min(.10)
            scale = (.15/lever).clamp(.20,1.20)
            # Independent joint perturbations sum. The contact-point RMS
            # budget is divided by sqrt(7), then checked against ready-pose
            # joint-limit margin so a wrist does not start with huge tails.
            sigma = (self.arm_noise_mm*.001/(7**.5)/lever).clamp(.005,.09)
            indices = slice(13*i,13*i+7)
            margin = torch.minimum(self.ready[indices]-self.limits[indices,0],
                                   self.limits[indices,1]-self.ready[indices])
            sigma = torch.minimum(sigma,margin/3.)
            hand_scale = scale.new_tensor([.40,.30,.45,.45,.45,.45])
            hand_sigma = scale.new_tensor([.025,.020,.035,.035,.035,.035])
            scales.extend((scale,hand_scale)); sigmas.extend((sigma/scale,hand_sigma/hand_scale))
            levers.append(lever)
        return torch.cat(scales),torch.cat(sigmas),torch.stack(levers)

    def make_seeds(self, size=8192, seed=None):
        """Generate global DR initial states; physical validation is a separate pass."""
        dev = self.device
        generator = torch.Generator(device=dev).manual_seed(self.seed if seed is None else seed)
        def rnd(*shape): return torch.rand(*shape,device=dev,generator=generator)
        offset = (rnd(size,3)-.5)*torch.tensor([.016,.016,.004],device=dev)
        yaw = (rnd(size)-.5)*.04
        box = torch.zeros(size,13,device=dev)
        box[:,:3] = box.new_tensor([.30,.20,.6125])+offset
        box[:,3:7] = quat_from_euler_xyz(torch.zeros_like(yaw),torch.zeros_like(yaw),yaw)
        table = torch.zeros(size,7,device=dev); table[:,3] = 1.
        table[:,:3] = table.new_tensor(logic.TABLE_CENTER)+offset
        q = self.robot.data.default_joint_pos[:1].repeat(size,1)
        targets = self.ready.repeat(size,1)
        for i,kin in enumerate(self.arms):
            T,_ = kin.fk_jac(targets[:,13*i:13*i+7])
            desired = T[:,:3,3]+offset
            solved,error = kin.solve(targets[:,13*i:13*i+7],desired,T[:,:3,:3],iterations=10)
            if error.max() > .001:
                raise RuntimeError('Seed IK position residual exceeds 1 mm')
            targets[:,13*i:13*i+7] = solved+(rnd(size,7)-.5)*.004
            targets[:,13*i+7:13*i+13] += (rnd(size,6)-.5)*.015
        q[:,self.ids] = targets
        for m in self.mimics:
            q[:,self.robot.joint_names.index(m['name'])] = q[:,self.robot.joint_names.index(m['parent'])]*m['mult']+m['offset']
        dr = torch.stack((.85+.30*rnd(size),.28+.14*rnd(size),.90+.20*rnd(size),
                          .90+.20*rnd(size),.30+.10*rnd(size),.25+.10*rnd(size)),-1)
        return {k:v.cpu() for k,v in dict(q=q,qd=torch.zeros_like(q),target=targets,box=box,table=table,dr=dr).items()}

    def restore(self, states, ids):
        n = len(ids)
        if not n: return
        s = {k:v.to(self.device) for k,v in states.items()}
        self.scene.reset(ids)
        self.robot.write_joint_state_to_sim(s['q'],s['qd'],env_ids=ids)
        self.targets[ids] = s['target']
        self.actions[ids] = self.targets[ids]/self.scale
        if self.servo is None:
            self.robot.set_joint_position_target(s['target'],joint_ids=self.ids,env_ids=ids)
        else:
            arm_q = s['q'][:,self.arm_ids]
            self.servo.reset(ids,arm_q,kp_scale=s['dr'][:,2],kd_scale=s['dr'][:,3])
            self.robot.set_joint_effort_target(self.servo.gravity(arm_q),joint_ids=self.arm_ids,env_ids=ids)
            if self.lab.implicit:
                # Frozen native reset proposals store the held motor reference
                # in target. Restoring measured q here removes the load-bearing
                # PD error for the first few ticks and can drop a valid grasp.
                reference=s['target'][:,self.arm_columns].clamp(arm_q-.12,arm_q+.12)
                reference=reference.clamp(self.servo.low,self.servo.high)
                self.servo.reference[ids]=reference
                self.robot.set_joint_position_target(reference,joint_ids=self.arm_ids,env_ids=ids)
            self.robot.set_joint_position_target(s['target'][:,self.hand_columns],joint_ids=self.hand_ids,env_ids=ids)
        for obj,key in ((self.box,'box'),(self.table,'table')):
            pose = s[key][:,:7].clone(); pose[:,:3] += self.scene.env_origins[ids]
            obj.write_root_pose_to_sim(pose,env_ids=ids)
            vel = s[key][:,7:13] if s[key].shape[1] == 13 else torch.zeros(n,6,device=self.device)
            obj.write_root_velocity_to_sim(vel,env_ids=ids)
        self.dr[ids] = s['dr']; self.mass[ids] = s['dr'][:,0]; self.friction[ids] = s['dr'][:,1]
        cpu_ids = ids.cpu()
        masses = self.box.root_physx_view.get_masses().clone()
        masses[cpu_ids,0] = s['dr'][:,0].cpu()
        self.box.root_physx_view.set_masses(masses,cpu_ids)
        inertia = self.box.root_physx_view.get_inertias().clone()
        half = torch.tensor(logic.BOX_HALF)
        diagonal = torch.stack(((half[1]**2+half[2]**2)/3,
                                (half[0]**2+half[2]**2)/3,
                                (half[0]**2+half[1]**2)/3))
        inertia[cpu_ids] = 0.
        flat_inertia = inertia.reshape(self.num_envs,-1)
        flat_inertia[cpu_ids,0] = s['dr'][:,0].cpu()*diagonal[0]
        flat_inertia[cpu_ids,4] = s['dr'][:,0].cpu()*diagonal[1]
        flat_inertia[cpu_ids,8] = s['dr'][:,0].cpu()*diagonal[2]
        self.box.root_physx_view.set_inertias(inertia,cpu_ids)
        for obj,static_col,dynamic_col in ((self.box,1,1),(self.table,4,5)):
            material = obj.root_physx_view.get_material_properties().clone()
            material[cpu_ids,:,0] = s['dr'][:,static_col].cpu()[:,None]
            material[cpu_ids,:,1] = s['dr'][:,dynamic_col].cpu()[:,None]
            material[cpu_ids,:,2] = 0.
            obj.root_physx_view.set_material_properties(material,cpu_ids)
        drives = slice(None) if self.servo is None or self.lab.implicit else self.hand_ids
        self.robot.write_joint_stiffness_to_sim(self.base_kp[None,drives]*s['dr'][:,2:3],joint_ids=drives,env_ids=ids)
        self.robot.write_joint_damping_to_sim(self.base_kd[None,drives]*s['dr'][:,3:4],joint_ids=drives,env_ids=ids)
        self.age[ids] = 0; self.dwell[ids] = 0
        self.had_push[ids] = False; self.had_receive[ids] = False
        self.episode_return[ids] = 0; self.episode_max_progress[ids] = 0
        self.progress[ids] = ((.20-s['box'][:,1])/.345).clamp(0,1)

    def capture(self, ids):
        box = self.box.data.root_state_w[ids].clone()
        box[:,:3] -= self.scene.env_origins[ids]
        table = self.table.data.root_state_w[ids,:7].clone()
        table[:,:3] -= self.scene.env_origins[ids]
        return {k:v.detach().cpu() for k,v in dict(q=self.robot.data.joint_pos[ids],
            qd=self.robot.data.joint_vel[ids],target=self.targets[ids],box=box,table=table,dr=self.dr[ids]).items()}

    def reset(self, seed=None, ids=None):
        if seed is not None: torch.manual_seed(seed)
        ids = torch.arange(self.num_envs,device=self.device) if ids is None else ids
        n = len(ids)
        if self.bank is None and self.lab is not None:
            states = self.nominal_states(n)
        elif self.bank is None:
            states = self.make_seeds(n, int(torch.randint(2**30,(1,)).item()))
            if not self.dr_enabled:
                states = self.nominal_states(n)
        else:
            index = torch.randint(len(self.bank['q']),(n,))
            self.bank_index[ids] = index.to(self.device)
            states = {k:v[index] for k,v in self.bank.items()}
        self.restore(states,ids)
        self.scene.write_data_to_sim(); self.sim.forward(); self.scene.update(self.physics_dt)
        self.last_state = None
        state = self.state()
        self.progress[ids] = logic.progress_pose(state)[0][ids]
        self.potential[ids] = logic.stage1_potential(state,self.reward_version)[ids]
        return self.observation(state)

    def nominal_states(self,n):
        q = self.robot.data.default_joint_pos[:1].repeat(n,1)
        box = torch.zeros(n,13); box[:,:3] = torch.tensor([.30,.20,.6125]); box[:,3] = 1.
        table = torch.tensor([*logic.TABLE_CENTER,1.,0,0,0]).repeat(n,1)
        dr = torch.tensor([1.,.35,1.,1.,.35,.30]).repeat(n,1)
        return dict(q=q.cpu(),qd=torch.zeros_like(q).cpu(),target=self.ready.repeat(n,1).cpu(),box=box,table=table,dr=dr)

    def physics(self, steps=None):
        if self.servo is not None:
            self.robot.set_joint_position_target(self.targets[:,self.hand_columns],joint_ids=self.hand_ids)
            self.servo.begin_tick(self.targets[:,self.arm_columns])
            for _ in range(self.lab.decimation if steps is None else steps):
                q = self.robot.data.joint_pos[:,self.arm_ids]
                dq = self.robot.data.joint_vel[:,self.arm_ids]
                command=self.servo.substep(q,dq)
                if self.lab.implicit:
                    self.robot.set_joint_position_target(command,joint_ids=self.arm_ids)
                else:self.robot.set_joint_effort_target(command,joint_ids=self.arm_ids)
                self.scene.write_data_to_sim(); self.sim.step(render=False); self.scene.update(self.physics_dt)
            return
        steps = 6 if steps is None else steps
        for _ in range(steps):
            self.robot.set_joint_position_target(self.targets,joint_ids=self.ids)
            gravity = self.robot.root_physx_view.get_gravity_compensation_forces()
            self.robot.set_joint_effort_target(gravity_feedforward(gravity,self.robot.joint_names,self.ids,self.mimics))
            self.scene.write_data_to_sim(); self.sim.step(render=False); self.scene.update(self.physics_dt)

    def state(self, contacts=None):
        pos = self.box.data.root_pos_w-self.scene.env_origins
        R = matrix_from_quat(self.box.data.root_quat_w)
        p,f = contacts if contacts is not None else contact_points(self.scene['box_contact'],self.num_envs,self.physics_dt)
        local = torch.einsum('nfwi,nij->nfwj',p-self.box.data.root_pos_w[:,None,None],R)
        fl = torch.einsum('nfwi,nij->nfwj',f,R)
        bottom = ((local[...,2]+.0625).abs()<.014) & (local[...,0].abs()<.185) & (local[...,1].abs()<.333)
        bottom &= fl[...,2] > .25*f.norm(dim=-1)
        upward = torch.where(bottom,f[...,2].clamp_min(0.),0.)
        loads,counts,centers,palms,wall,totals = [],[],[],[],[],[]
        for i,sign in enumerate((1,-1)):
            base = i*17
            per_finger = upward[:,base+5:base+17].reshape(self.num_envs,4,3,16).sum((-1,-2))
            load = per_finger.sum(-1)
            loads.append(load); counts.append((per_finger>.05).sum(-1))
            centers.append((upward[:,base+5:base+17]*local[:,base+5:base+17,:,0]).sum((1,2))/load.clamp_min(.001))
            mask = ((local[:,base:base+17,:,1]-sign*.32).abs()<.016)
            mask &= (local[:,base:base+17,:,2].abs()<.078)
            normal = (-sign*fl[:,base:base+17,:,1]).clamp_min(0.)
            mask &= normal>.50*f[:,base:base+17].norm(dim=-1)
            wall.append(torch.where(mask,normal,0.).sum((1,2)))
            palms.append(torch.where(mask[:,0],normal[:,0],0.).sum(-1))
            totals.append(f[:,base:base+17].norm(dim=-1).sum((1,2)))
        table_pos = self.table.data.root_pos_w-self.scene.env_origins
        height = table_pos[:,2]+.10
        edge = table_pos[:,1]-.32
        leftpt = pos+(R@pos.new_tensor([0,.32,-.0625])[None,:,None]).squeeze(-1)
        rightpt = pos+(R@pos.new_tensor([0,-.32,-.0625])[None,:,None]).squeeze(-1)
        palms_pos = self.robot.data.body_pos_w[:,self.palm_ids]-self.scene.env_origins[:,None]
        palm_R = matrix_from_quat(self.robot.data.body_quat_w[:,self.palm_ids])
        # The receiver stays outside the platform until the bottom is exposed.
        desired = torch.stack((pos+pos.new_tensor([0,.344,.120]),
                               pos+pos.new_tensor([0,-.336,.0725])),-2)
        desired[:,1,1] = torch.minimum(desired[:,1,1],edge-.055)
        desired[:,1,2] = torch.maximum(desired[:,1,2],height+.135)
        if self.reward_version in ('v3','v4'):
            # The first pilot wedged the box against a stationary receiver.
            # A 60mm palm/side gap lets the curled fingers receive the bottom
            # while moving out with the box, instead of reaching inward.
            desired[:,1,1] = torch.minimum(pos[:,1]-.380,edge-.075)
            desired[:,1,2] = height+.145
            desired[:,0,2] = pos[:,2]+.130
        hook = torch.diag_embed(pos.new_tensor([[-1,1,-1],[1,-1,-1]]))
        orientation = torch.acos(((palm_R*hook[None]).sum((-1,-2))-1).div(2).clamp(-1,1))
        reach = (palms_pos-desired).norm(dim=-1)
        reach_vector = palms_pos-desired
        if self.reward_version in ('v6','v7'):
            desired,reach_vector,reach,orientation = logic.hand_geometry(pos,R,palms_pos,palm_R)
        vectors = self.scene['box_contact'].data.force_matrix_w[:,0]
        q = self.robot.data.joint_pos[:,self.ids]
        margin = torch.minimum(q-self.limits[:,0],self.limits[:,1]-q)
        arm_margin = torch.cat((margin[:,:7],margin[:,13:20]),-1)
        table_forces = self.scene['table_contact'].data.force_matrix_w[:,0]
        hand_table = table_forces[:,self.arm_body_count:].norm(dim=-1).reshape(self.num_envs,2,self.hand_body_count).sum(-1)
        state = dict(pos=pos,R=R,palms=palms_pos,palm_R=palm_R,desired_palms=desired,
            reach=reach,reach_vector=reach_vector,hand_orientation_error=orientation,
            bottom_load=torch.stack(loads,-1),finger_count=torch.stack(counts,-1),
            support_x=torch.stack(centers,-1),palm_load=torch.stack(palms,-1),
            left_push=wall[0],right_block=wall[1],forces=torch.stack(totals,-1),
            platform_load=vectors[:,-1,2].clamp_min(0.),
            body_force=vectors[:,34:-1].norm(dim=-1).sum(-1),
            arm_table_force=table_forces[:,:self.arm_body_count].norm(dim=-1).sum(-1),hand_table_force=hand_table,
            clearance=pos[:,2]-(R[:,2].abs()*pos.new_tensor(logic.BOX_HALF)).sum(-1)-height,
            tilt=torch.acos(R[:,2,2].clamp(-1,1)),yaw=torch.atan2(R[:,1,0],R[:,0,0]),
            roll=torch.atan2(R[:,2,1],R[:,2,2]),left_gap=leftpt[:,2]-height,right_gap=rightpt[:,2]-height,
            com_edge=edge-pos[:,1],center_height_error=pos[:,2]-(height+.0625),
            x_error=pos[:,0]-.30,goal_error=(pos-pos.new_tensor(logic.GOAL)).norm(dim=-1),
            speed=self.box.data.root_lin_vel_w.norm(dim=-1),spin=self.box.data.root_ang_vel_w.norm(dim=-1),
            weight=self.mass*9.81,table_pos=table_pos,edge=edge,height=height,
            joint_limit_cost=(torch.relu(.15-arm_margin)/.15).square().mean(-1).clamp_max(1.))
        if self.reward_version in ('v6','v7'):
            goal = torch.stack((table_pos[:,0]-.1525,edge-.025,height+.0625),-1)
            linear = self.robot.data.body_lin_vel_w[:,self.palm_ids]
            angular = self.robot.data.body_ang_vel_w[:,self.palm_ids]
            state.update(stage1_start_y=table_pos[:,1],stage1_span=table_pos[:,1]-goal[:,1],
                stage1_x_error=pos[:,0]-goal[:,0],x_error=pos[:,0]-goal[:,0],stage1_goal=goal,
                contact_speed=(linear.square().sum(-1)+logic.FINGER_LEVER**2*angular.square().sum(-1)).sqrt(),
                arm_levers=self.levers,velocity_y=self.box.data.root_lin_vel_w[:,1],
                arm_margin_min=arm_margin.reshape(self.num_envs,2,7).amin(-1))
        return state

    def observation(self, state=None):
        s = self.state() if state is None else state
        q = self.robot.data.joint_pos[:,self.ids]/torch.pi
        qd = self.robot.data.joint_vel[:,self.ids]/2.
        onehot = q.new_tensor([1.,0,0]).repeat(self.num_envs,1)
        def flat(x): return x.reshape(self.num_envs,-1)
        return torch.cat((q,qd,self.targets/torch.pi,2*s['pos'],flat(s['R'][:,:,:2]),
            self.box.data.root_lin_vel_w,self.box.data.root_ang_vel_w,
            2*flat(s['palms']),flat(s['palm_R'][...,:2]),
            5*flat(s['reach_vector']),2*s['table_pos'],
            2*(s.get('stage1_goal',q.new_tensor(logic.GOAL)[None])-s['pos']),
            s['bottom_load']/10.,s['finger_count']/4.,s['palm_load']/10.,s['forces']/20.,
            s['hand_table_force']/20.,(s['platform_load']/10.)[:,None],(s['left_push']/10.)[:,None],
            (s['arm_table_force']/20.)[:,None],(s['body_force']/20.)[:,None],
            (self.age/self.max_steps)[:,None],(self.dwell/logic.DWELL[0])[:,None],
            self.had_push[:,None].float(),self.had_receive[:,None].float(),onehot),-1).clamp(-10,10)

    def step(self, actions, auto_reset=True):
        previous_targets = self.targets.clone()
        self.targets = absolute_targets(actions,self.scale,self.limits)
        self.actions = actions.clone()
        self.physics()
        self.age += 1
        s = self.state()
        if self.reward_version == 'v7':
            s['command_limit_excess'] = (actions*self.scale-self.targets).abs()
        self.had_push |= s['left_push'] > .4
        self.had_receive |= s['bottom_load'][:,1] > .5
        gate = logic.gates(s)[:,0] & self.had_push & self.had_receive
        self.dwell = torch.where(gate,self.dwell+1,0)
        success = self.dwell >= logic.DWELL[0]
        failed = logic.failure(s,torch.isfinite(self.robot.data.joint_pos).all(-1))
        timeout = self.age >= self.max_steps
        done = success | failed | timeout
        target_delta = self.targets-previous_targets
        if self.reward_version not in ('v6','v7'): target_delta = target_delta/self.scale
        reward,terms = logic.reward(s,self.progress,target_delta,
            self.robot.data.joint_vel[:,self.ids],success,failed | (timeout & ~success),self.reward_version,
            previous_potential=self.potential)
        self.progress = terms['progress'].clone()
        self.potential.copy_(terms['potential'])
        self.episode_return += reward
        self.episode_max_progress = torch.maximum(self.episode_max_progress,self.progress)
        self.last_state,self.last_terms = s,terms
        info = dict(success=success.clone(),failed=failed.clone(),timeout=timeout.clone(),
                    state=s,terms=terms,terminal_observation=self.observation(s))
        ended = done.nonzero().flatten()
        for i in ended.tolist():
            self.completed.append(dict(success=bool(success[i]),failed=bool(failed[i]),
                timeout=bool(timeout[i]),length=int(self.age[i]),reward=float(self.episode_return[i]),
                max_progress=float(self.episode_max_progress[i]),com_edge=float(s['com_edge'][i]),
                right_load=float(s['bottom_load'][i,1]),left_push=float(s['left_push'][i])))
        if len(ended) and auto_reset:
            self.reset(ids=ended)
            obs = self.observation()
        else:
            obs = info['terminal_observation']
        return obs,reward,done,info
