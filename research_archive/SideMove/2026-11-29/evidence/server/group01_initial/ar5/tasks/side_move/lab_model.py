"""The fitted DexGym lab articulation and its arm-only torque interface."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import torch

from ar5.lab_control import ARM_NAMES, SERVO_DT, SUBSTEPS, LabArmServo
from .joint.lab_retarget import lab_arms
from .stage1_probe.logic import ARM_VELOCITY_LIMIT, HAND_VELOCITY_LIMIT
from .stage1_probe.scene import HAND_BODIES, JOINTS


class LabSideMoveModel:
    physics_dt = SERVO_DT
    decimation = SUBSTEPS
    palm_bodies = ('L_hand_base_link', 'R_hand_base_link')
    hand_bodies = tuple(f'{side}_hand_{link}' for side in ('L', 'R') for link in HAND_BODIES)
    arm_bodies = ('column',) + tuple(f'{side}_arm_link{i}' for side in ('L', 'R') for i in range(1, 8))
    arm_bodies += ('L_hand_flange', 'R_hand_flange')
    arm_names = ARM_NAMES
    hand_names = tuple(f'{side}_hand_Joint{i}' for side in ('L', 'R') for i in range(6))
    active_names = (*ARM_NAMES[:7], *hand_names[:6], *ARM_NAMES[7:], *hand_names[6:])
    hand_drives = {joint['name'].replace('_B06_', '_hand_'): joint
                   for joint in JOINTS['active_joints'] if '_B06_' in joint['name']}

    def __init__(self, root, stage_ready, gain_profile='sidemove'):
        self.root = Path(root)
        self.urdf = self.root / 'assets/robot/lab/robot.urdf'
        self.usd = self.root / 'assets/robot/usd/lab/robot.usd'
        self.pd_report = self.root / 'reports/lab_arm_pd.json'
        receipt = self.usd.with_name('asset_manifest.json')
        self.gain_profile = gain_profile
        if not all(path.is_file() for path in (self.usd, self.urdf, self.pd_report, receipt)):
            raise FileNotFoundError(f'Prepare the pinned DexGym lab assets under {self.root}')
        self.revision = json.loads(receipt.read_text())['dexgym_commit']
        self.stage_ready = torch.as_tensor(stage_ready, dtype=torch.float32)
        if self.stage_ready.shape != (4, 26) or not torch.isfinite(self.stage_ready).all():
            raise ValueError('Expected four finite 26-axis ready targets for the lab model')
        joints = {joint.get('name'): joint for joint in ET.parse(self.urdf).getroot().findall('joint')}
        self.limits = {name: joints[name].find('limit').attrib for name in self.active_names}
        self.mimics = tuple(
            dict(name=name, parent=mimic.get('joint'), mult=float(mimic.get('multiplier', '1')),
                 offset=float(mimic.get('offset', '0')))
            for name, joint in joints.items() if (mimic := joint.find('mimic')) is not None
        )
        if len(self.mimics) != 20:
            raise ValueError('The lab model must provide all 20 B06 mimic joints')

    def fingerprints(self):
        paths = [self.urdf, self.pd_report, self.usd, *sorted(self.usd.parent.glob('configuration/*.usd'))]
        result = {}
        for path in paths:
            with path.open('rb') as file:
                result[str(path.relative_to(self.root))] = hashlib.file_digest(file, 'sha256').hexdigest()
        return result

    def articulation(self, ready):
        initial = dict(zip(self.active_names, ready, strict=True))
        for joint in self.mimics:
            initial[joint['name']] = initial[joint['parent']] * joint['mult'] + joint['offset']
        return ArticulationCfg(
            prim_path='{ENV_REGEX_NS}/Robot',
            spawn=sim.UsdFileCfg(
                usd_path=str(self.usd), activate_contact_sensors=True,
                rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.),
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=32,
                    solver_velocity_iteration_count=8)),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial, joint_vel={'.*': 0.}),
            actuators={
                'arms': ImplicitActuatorCfg(
                    joint_names_expr=list(ARM_NAMES), stiffness=0., damping=0., friction=0.,
                    dynamic_friction=0., viscous_friction=0.,
                    effort_limit_sim={name: float(self.limits[name]['effort']) for name in ARM_NAMES},
                    velocity_limit_sim={name: min(ARM_VELOCITY_LIMIT, float(self.limits[name]['velocity']))
                                        for name in ARM_NAMES}),
                'hands': ImplicitActuatorCfg(
                    joint_names_expr=list(self.hand_names),
                    stiffness={name: self.hand_drives[name]['kp'] for name in self.hand_names},
                    damping={name: self.hand_drives[name]['kd'] for name in self.hand_names},
                    effort_limit_sim={name: float(self.limits[name]['effort']) for name in self.hand_names},
                    velocity_limit_sim=HAND_VELOCITY_LIMIT),
            },
        )

    def arms(self, device):
        return lab_arms(self.urdf, device)

    def servo(self, num_envs, device):
        return LabArmServo(num_envs, device, self.urdf, self.pd_report,
                           max_speed=ARM_VELOCITY_LIMIT, gain_profile=self.gain_profile)
