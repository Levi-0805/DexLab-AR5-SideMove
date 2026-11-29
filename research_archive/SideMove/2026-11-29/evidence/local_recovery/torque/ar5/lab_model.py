"""DexGym lab model contract and bare-arm gravity, independent of Isaac Sim."""
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ar5 import ROOT
from ar5.reference.kinematics import TensorArm

ASSET = ROOT / 'assets/dexgym_lab'
URDF = ASSET / 'assets/robot/lab/robot.urdf'
USD = ASSET / 'generated/robot.usd'
PD_PROFILE = 'warehouse'
ARM_NAMES = [f'{s}_joint{i}' for s in 'LR' for i in range(1, 8)]
ACTIVE = [n for s in 'LR' for n in
          [*[f'{s}_joint{i}' for i in range(1, 8)], *[f'{s}_hand_Joint{i}' for i in range(6)]]]


def transform(origin):
    value = np.eye(4)
    if origin is not None:
        value[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        value[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return value


def chain(side, tip=None):
    model = ET.parse(URDF)
    parents = {j.find('child').get('link'): j for j in model.findall('joint')}
    link, result = tip or f'{side}_hand_base_link', []
    names = [f'{side}_joint{i}' for i in range(1, 8)]
    while link in parents:
        joint = parents[link]
        name = joint.get('name')
        index = names.index(name) if name in names else None
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ') if index is not None else None
        result.append((transform(joint.find('origin')), index, axis, name))
        link = joint.find('parent').get('link')
    limits = {j.get('name'): j.find('limit') for j in model.findall('joint')}
    return SimpleNamespace(chain=result[::-1], lo=[float(limits[n].get('lower')) for n in names],
                           hi=[float(limits[n].get('upper')) for n in names])


def arm(side, device='cpu', dtype=torch.float32):
    return TensorArm(chain(side), device, dtype)


def contract():
    model = ET.parse(URDF)
    joints = {j.get('name'): j for j in model.findall('joint')}
    gains = json.loads((ASSET / 'reports/lab_arm_pd.json').read_text())
    if gains['arms'] != ARM_NAMES:
        raise ValueError('Unexpected fitted-arm calibration order')
    active = []
    for name in ACTIVE:
        j = joints[name]
        row = dict(name=name, body=j.find('child').get('link'))
        row.update({k: float(j.find('limit').get(k)) for k in ('lower', 'upper', 'effort', 'velocity')})
        k = ARM_NAMES.index(name) if name in ARM_NAMES else None
        row['kp'] = gains['profiles'][PD_PROFILE]['kp_nm_rad'][k] if k is not None else 6.
        row['kd'] = gains['profiles'][PD_PROFILE]['kd_nm_s_rad'][k] if k is not None else .20
        active.append(row)
    mimic = [dict(name=j.get('name'), parent=j.find('mimic').get('joint'),
                  mult=float(j.find('mimic').get('multiplier', '1')), offset=float(j.find('mimic').get('offset', '0')))
             for j in joints.values() if j.find('mimic') is not None]
    return dict(active_joints=active, mimic_joints=mimic)


def _gravity(q, transforms, axes_local, centers, masses):
    """Gradient of bare-link gravitational potential; no hand/flange mass."""
    n = q.shape[0]
    T = transforms[0].expand(n, 4, 4)
    axes, pivots, coms = [], [], []
    eye = torch.eye(3, device=q.device, dtype=q.dtype)
    for i in range(7):
        T = T @ transforms[i + 1]
        a = axes_local[i]
        axes.append((T[:, :3, :3] @ a).clone())
        pivots.append(T[:, :3, 3].clone())
        x, y, z = a.unbind()
        skew = torch.stack((x*0, -z, y, z, x*0, -x, -y, x, x*0)).reshape(3, 3)
        c, s = q[:, i].cos()[:, None, None], q[:, i].sin()[:, None, None]
        R = c*eye + s*skew + (1-c)*torch.outer(a, a)
        new_rotation = T[:, :3, :3] @ R
        T = torch.cat((torch.cat((new_rotation, T[:, :3, 3:4]), -1), T[:, 3:4]), 1)
        coms.append((T[:, :3, :3] @ centers[i]) + T[:, :3, 3])
    axes = torch.stack(axes, 1)
    delta = torch.stack(coms, 1)[:, :, None] - torch.stack(pivots, 1)[:, None]
    jac_z = torch.linalg.cross(axes[:, None].expand_as(delta), delta, dim=-1)[..., 2]
    ancestry = torch.ones((7, 7), device=q.device, dtype=q.dtype).tril()
    return (jac_z * masses[None, :, None] * ancestry * 9.81).sum(1)


class BareGravity:
    def __init__(self, device='cpu', dtype=torch.float32, compile=False):
        model = ET.parse(URDF)
        links = {l.get('name'): l for l in model.findall('link')}
        self.parameters = []
        for side in 'LR':
            ch = chain(side, f'{side}_arm_link7').chain
            base = np.eye(4)
            transforms, axes = [], []
            for T, index, axis, _ in ch:
                if index is None:
                    base = base @ T
                else:
                    transforms.append(T); axes.append(axis)
            centers, masses = [], []
            for i in range(1, 8):
                inertial = links[f'{side}_arm_link{i}'].find('inertial')
                centers.append(transform(inertial.find('origin'))[:3, 3])
                masses.append(float(inertial.find('mass').get('value')))
            self.parameters.append(tuple(torch.as_tensor(np.asarray(x), device=device, dtype=dtype)
                                         for x in ([base, *transforms], axes, centers, masses)))
        self.evaluate = torch.compile(_gravity) if compile else _gravity

    def __call__(self, q):
        return torch.cat([self.evaluate(q[:, i*7:(i+1)*7], *params)
                          for i, params in enumerate(self.parameters)], -1)
