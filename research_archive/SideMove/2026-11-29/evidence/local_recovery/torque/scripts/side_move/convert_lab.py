"""Convert the pinned DexGym fitted model, retaining distinct palm contact bodies."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bare', action='store_true', help='Independent bare-arm gravity validation asset')
p.add_argument('--force', action='store_true')
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a)

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from pxr import Usd, UsdPhysics, PhysxSchema
from ar5.lab_model import ASSET, URDF
from ar5.lab_model import transform
from scipy.spatial.transform import Rotation
import numpy as np

out = ASSET / 'generated' / ('bare' if a.bare else '')
out.mkdir(parents=True, exist_ok=True)
tree = ET.parse(URDF)
if a.bare:
    removed = {l.get('name') for l in tree.findall('link') if '_hand_' in l.get('name')}
    for l in tree.findall('link'):
        if l.get('name') in removed:
            tree.getroot().remove(l)
    for j in tree.findall('joint'):
        if j.find('child').get('link') in removed:
            tree.getroot().remove(j)
# Keep real palm/flange bodies separate for contact accounting, but eliminate
# massless coordinate-only frames. PhysX otherwise assigns a default 1 kg body
# to the original tool-frame marker when fixed-joint merging is disabled.
links = {l.get('name'):l for l in tree.findall('link')}
for joint in list(tree.findall('joint')):
    child = joint.find('child').get('link')
    link = links[child]
    mass = link.find('inertial/mass')
    if (joint.get('type') != 'fixed' or any(link.find(k) is not None for k in ('visual','collision'))
            or (mass is not None and float(mass.get('value')) > 0)):
        continue
    for successor in tree.findall('joint'):
        if successor.find('parent').get('link') != child:
            continue
        T = transform(joint.find('origin')) @ transform(successor.find('origin'))
        origin = successor.find('origin')
        if origin is None:
            origin = ET.SubElement(successor, 'origin')
        origin.set('xyz',' '.join(f'{v:.15g}' for v in T[:3,3]))
        origin.set('rpy',' '.join(f'{v:.15g}' for v in Rotation.from_matrix(T[:3,:3]).as_euler('xyz')))
        successor.find('parent').set('link',joint.find('parent').get('link'))
    tree.getroot().remove(joint); tree.getroot().remove(link)
for mesh in tree.findall('.//mesh'):
    mesh.set('filename', str((URDF.parent / mesh.get('filename')).resolve()))
staged = out / 'robot.urdf'
tree.write(staged, encoding='utf-8', xml_declaration=True)
cfg = UrdfConverterCfg(asset_path=str(staged), usd_dir=str(out), usd_file_name='robot.usd',
    force_usd_conversion=a.force, fix_base=True, merge_fixed_joints=False,
    make_instanceable=False, self_collision=False, collider_type='convex_hull',
    convert_mimic_joints_to_normal_joints=False,
    joint_drive=UrdfConverterCfg.JointDriveCfg(drive_type='force',
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.)))
c = UrdfConverter(cfg)
stage = Usd.Stage.Open(c.usd_path)
prefix = str(stage.GetDefaultPrim().GetPath())
for j in tree.findall('joint[mimic]'):
    m = j.find('mimic')
    follower = stage.GetPrimAtPath(prefix + '/joints/' + j.get('name'))
    parent = stage.GetPrimAtPath(prefix + '/joints/' + m.get('joint'))
    if not follower or not parent:
        raise RuntimeError('Importer omitted a hand mimic joint')
    axis = 'rot' + UsdPhysics.RevoluteJoint(follower).GetAxisAttr().Get()
    api = PhysxSchema.PhysxMimicJointAPI.Apply(follower, axis)
    api.CreateReferenceJointRel().SetTargets([parent.GetPath()])
    api.CreateReferenceJointAxisAttr('rot' + UsdPhysics.RevoluteJoint(parent).GetAxisAttr().Get())
    api.CreateGearingAttr(-float(m.get('multiplier', '1')))
    api.CreateOffsetAttr(-float(m.get('offset', '0')))
stage.GetRootLayer().Save()
print('LAB_ASSET', c.usd_path, flush=True)
app.app.close()
