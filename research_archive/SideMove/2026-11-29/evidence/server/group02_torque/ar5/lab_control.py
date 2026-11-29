"""Fitted-arm host PD with bare-arm-only gravity compensation in simulation.

The SDK receives user torque only. Zero net joint friction follows DexGym lab's
ideal compensated baseline. Hand/flange gravity is deliberately NOT compensated.
"""
import torch
import xml.etree.ElementTree as ET
from ar5.lab_model import ARM_NAMES, URDF, contract

SERVO_DT = .001
POLICY_DT = .020
# Same tracking-lag budget as DexGym's direct-torque reaching controller.
LAG_LIMIT = .12


def limited_position_target(previous, measured, target, max_delta, low, high, lag_limit=LAG_LIMIT):
    desired = target.clamp(measured-lag_limit, measured+lag_limit).clamp(low, high)
    return (previous+(desired-previous).clamp(-max_delta, max_delta)).clamp(low, high)


def user_torque(reference, q, dq, kp, kd, previous, cap, slew, dt=SERVO_DT):
    pd = (kp*(reference-q)-kd*dq).clamp(-cap, cap)
    return previous+(pd-previous).clamp(-slew*dt, slew*dt)


class NativeBareGravity:
    """Same potential gradient, using native link poses instead of repeating FK.

    Only the fourteen original arm bodies enter this sum. Distinct hand/flange
    bodies are excluded, while their real gravity remains active in PhysX.
    """
    def __init__(self, robot):
        self.robot=robot
        self.ids=robot.find_bodies([f'{s}_arm_link{i}' for s in 'LR' for i in range(1,8)],preserve_order=True)[0]
        tree=ET.parse(URDF)
        device=robot.device
        self.axes=torch.tensor([[float(v) for v in tree.find(f"joint[@name='{n}']/axis").get('xyz').split()]
                               for n in ARM_NAMES],device=device)
        nominal=torch.tensor([float(tree.find(f"link[@name='{s}_arm_link{i}']/inertial/mass").get('value'))
                              for s in 'LR' for i in range(1,8)],device=device)
        actual=robot.root_physx_view.get_masses()[:,self.ids].to(device)
        if not torch.allclose(actual,nominal.expand_as(actual),atol=1e-5,rtol=1e-5):
            raise ValueError('Native arm body mass differs from the bare-arm model')
        self.weights=actual.reshape(-1,2,7,1)*torch.ones(7,7,device=device).tril()*9.81

    def __call__(self, q=None):
        quat=self.robot.data.body_link_quat_w[:,self.ids]
        axis=self.axes.expand(len(quat),-1,-1)
        cross=2*torch.linalg.cross(quat[...,1:],axis)
        axis=axis+quat[...,:1]*cross+torch.linalg.cross(quat[...,1:],cross)
        pivots=self.robot.data.body_link_pos_w[:,self.ids].reshape(-1,2,7,3)
        com=self.robot.data.body_com_pos_w[:,self.ids].reshape(-1,2,7,3)
        delta=com[:,:,:,None,:]-pivots[:,:,None,:,:]
        axis=axis.reshape(-1,2,1,7,3).expand_as(delta)
        jac_z=torch.linalg.cross(axis,delta,dim=-1)[...,2]
        return (jac_z*self.weights).sum(2).flatten(1)


class LabServo:
    def __init__(self, robot, active_ids, device):
        self.robot = robot
        self.ids = robot.find_joints(ARM_NAMES, preserve_order=True)[0]
        self.action_ids = [*range(7), *range(13, 20)]
        self.hand_ids = [i for i in active_ids if i not in self.ids]
        rows = {j['name']: j for j in contract()['active_joints']}
        tensor = lambda key: torch.tensor([rows[n][key] for n in ARM_NAMES], device=device)
        self.kp, self.kd, self.cap = tensor('kp'), tensor('kd'), tensor('effort')
        self.low, self.high, self.speed = tensor('lower')+.01, tensor('upper')-.01, tensor('velocity')
        self.slew = self.cap/.10
        self.reference = robot.data.joint_pos[:, self.ids].clone()
        self.start = self.reference.clone()
        self.tau = torch.zeros_like(self.reference)
        self.kp_factor = torch.ones_like(self.reference[:, :1])
        self.kd_factor = torch.ones_like(self.kp_factor)
        self.gravity = NativeBareGravity(robot)
        self.last_gravity = torch.zeros_like(self.reference)
        self.last_total = torch.zeros_like(self.reference)
        self.saturated = torch.zeros(len(self.reference), dtype=torch.long, device=device)

    def reset(self, ids, state=None):
        self.reference[ids] = self.robot.data.joint_pos[ids][:, self.ids] if state is None else state[:, :14]
        self.tau[ids] = 0. if state is None else state[:, 14:]
        self.start[ids] = self.reference[ids]
        self.saturated[ids] = 0

    def capture(self, ids):
        return torch.cat((self.reference[ids], self.tau[ids]), -1)

    def begin(self):
        self.start.copy_(self.reference)

    def tick(self, target, fraction):
        q, dq = self.robot.data.joint_pos[:, self.ids], self.robot.data.joint_vel[:, self.ids]
        ramp = torch.lerp(self.start, target[:, self.action_ids], fraction)
        self.reference = limited_position_target(self.reference, q, ramp, self.speed*SERVO_DT, self.low, self.high)
        self.tau = user_torque(self.reference, q, dq, self.kp*self.kp_factor, self.kd*self.kd_factor,
                               self.tau, self.cap, self.slew)
        self.last_gravity = self.gravity(q)
        demand = self.tau+self.last_gravity
        self.saturated += (demand.abs() >= self.cap).any(-1).long()
        self.last_total = demand.clamp(-self.cap, self.cap)
        self.robot.set_joint_effort_target(self.last_total, joint_ids=self.ids)
