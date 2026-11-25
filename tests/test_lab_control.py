"""Physical and actuator invariants independent of the native simulator."""
import xml.etree.ElementTree as ET
import numpy as np
import torch

from ar5.lab_model import BareGravity, URDF, chain, transform, contract
from ar5.reference.kinematics import TensorArm
from ar5.lab_control import user_torque, limited_position_target


def test_bare_gravity_is_gradient_of_arm_link_potential_only():
    tree = ET.parse(URDF)
    links = {l.get('name'): l for l in tree.findall('link')}
    torch.manual_seed(30)
    q = torch.randn(3, 14, dtype=torch.float64)*.4
    model = BareGravity(dtype=torch.float64)
    expected = torch.zeros_like(q)
    def potential(values):
        u = torch.zeros(len(values), dtype=values.dtype)
        for side_index, side in enumerate('LR'):
            for link_index in range(1, 8):
                name = f'{side}_arm_link{link_index}'
                spec = chain(side, name)
                # TensorArm returns the body link frame even when the chain ends early.
                kin = TensorArm(spec, dtype=values.dtype)
                T, _ = kin.fk_jac(values[:, side_index*7:(side_index+1)*7])
                inertial = links[name].find('inertial')
                center = torch.tensor(transform(inertial.find('origin'))[:3,3], dtype=values.dtype)
                z = (T[:,:3,:3]@center+T[:,:3,3])[:,2]
                u += float(inertial.find('mass').get('value'))*9.81*z
        return u
    for axis in range(14):
        plus, minus = q.clone(), q.clone()
        plus[:,axis] += 1e-5; minus[:,axis] -= 1e-5
        expected[:,axis] = (potential(plus)-potential(minus))/(2e-5)
    torch.testing.assert_close(model(q), expected, atol=1e-7, rtol=1e-7)


def test_user_torque_saturates_then_limits_rate_and_opposes_velocity():
    one = torch.ones(2, 14)
    got = user_torque(one, one*0, one*0, one*100, one, one*0, one*10, one*20, dt=.001)
    torch.testing.assert_close(got, one*.02)
    damping = user_torque(one*0, one*0, one*2, one*100, one*3,
                          one*0, one*10, one*1e6)
    torch.testing.assert_close(damping, one*-6)
    # No gravity term is silently added to the command sent to the SDK.
    torch.testing.assert_close(user_torque(one,one,one*0,one*100,one,one*0,one*10,one*20),one*0)


def test_servo_reference_respects_speed_lag_and_limits():
    q = torch.tensor([[0., .4, -.4]])
    result = limited_position_target(q,q,torch.tensor([[3.,3.,-3.]]),
                                     torch.tensor([.01,.01,.01]),torch.full((3,),-.405),torch.full((3,),.405))
    torch.testing.assert_close(result,torch.tensor([[.01,.405,-.405]]))
    result = limited_position_target(q,q,torch.full_like(q,3.),torch.full_like(q,10.),
                                     torch.full_like(q,-3.),torch.full_like(q,3.),lag_limit=.35)
    torch.testing.assert_close(result,q+.35)


def test_lab_contract_has_supplier_mass_and_full_hand_mimics():
    spec = contract()
    assert len(spec['active_joints']) == 26 and len(spec['mimic_joints']) == 20
    tree = ET.parse(URDF)
    links = {l.get('name'): l for l in tree.findall('link')}
    for side in 'LR':
        masses = [float(links[f'{side}_arm_link{i}'].find('inertial/mass').get('value')) for i in range(1,8)]
        assert abs(sum(masses)-9.466) < 1e-6
        wrist = [float(l.find('inertial/mass').get('value')) for n,l in links.items()
                 if n.startswith(f'{side}_hand_') and l.find('inertial/mass') is not None]
        assert abs(sum(wrist)-.5016) < 1e-6
