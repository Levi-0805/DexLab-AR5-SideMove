"""Prepare the pinned DexGym lab articulation for SideMove contact sensing."""
import argparse
import json
import os
from pathlib import Path
import posixpath
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / '.migration-cache/dexgym-lab'
REVISION = 'd543ab109c5e45ee2f203e8b01a978edd547cbcc'
REMOTE = 'https://github.com/Levi-0805/DexGym.git'
SOURCE_MODEL = 'assets/robot/lab/robot.urdf'
SUPPORT_FILES = (
    SOURCE_MODEL,
    'assets/robot/joint_config.json',
    'reports/lab_arm_pd.json',
    'reports/lab_arm_pd_bare.json',
    'tools/build_robot.py',
    'dexgym/__init__.py',
    'dexgym/reaching/__init__.py',
    'dexgym/reaching/geometry.py',
    'dexgym/reaching/workspace.py',
    'dexgym/reaching/control.py',
    'dexgym/reaching/baselines.py',
    'dexgym/resources/floor.usda',
    'configs/bimanual_reach.json',
)
CONTACT_JOINTS = frozenset(
    f'{side}_{suffix}' for side in ('L', 'R') for suffix in ('hand_flange_fixed', 'hand_mount')
)
SSH_COMMAND = (
    'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no '
    '-o ConnectTimeout=12 -o "ProxyCommand=nc -X connect -x 127.0.0.1:7897 %h %p"'
)


def checkout_inputs(cache):
    env = os.environ.copy()
    env.setdefault('GIT_SSH_COMMAND', SSH_COMMAND)
    env['GIT_TERMINAL_PROMPT'] = '0'
    if not (cache / '.git').is_dir():
        cache.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ['git', 'clone', '--depth', '1', '--filter=blob:none', '--no-checkout',
             '--single-branch', '--branch', 'lab', REMOTE, str(cache)], check=True, env=env,
        )
    git = ['git', '-C', str(cache)]
    if subprocess.run([*git, 'cat-file', '-e', f'{REVISION}^{{commit}}'], env=env).returncode:
        subprocess.run([*git, 'fetch', '--depth', '1', 'origin', REVISION], check=True, env=env)
    source = ET.fromstring(subprocess.check_output([*git, 'show', f'{REVISION}:{SOURCE_MODEL}'], env=env))
    mesh_paths = {
        posixpath.normpath(posixpath.join(posixpath.dirname(SOURCE_MODEL), mesh.attrib['filename']))
        for mesh in source.findall('.//mesh')
    }
    paths = [*SUPPORT_FILES, *sorted(mesh_paths)]
    # A path-limited restore on a partial clone can start a separate SSH fetch for every missing blob.
    objects = subprocess.check_output(
        [*git, 'rev-list', '--objects', '--no-object-names', '--missing=print', REVISION, '--', *paths],
        env=env, text=True,
    )
    missing = [oid[1:] for oid in objects.splitlines() if oid.startswith('?')]
    if missing:
        subprocess.run(
            [*git, '-c', 'fetch.negotiationAlgorithm=noop', 'fetch', '--no-tags', '--no-write-fetch-head', '--no-auto-gc',
             '--recurse-submodules=no', '--filter=blob:none', 'origin', '--stdin'],
            input='\n'.join(missing) + '\n', env=env, text=True, check=True,
        )
    subprocess.run(
        [*git, 'restore', '--source', REVISION, '--staged', '--worktree', '--', *paths], check=True, env=env,
    )
    print(f'DexGym {REVISION}: {len(mesh_paths)} mesh files', flush=True)


def stage_model(source_path, staged_path, bare_arms):
    from tools.build_robot import copy_urdf_with_mesh_paths

    copy_urdf_with_mesh_paths(source_path, staged_path, bare_arms=bare_arms)
    tree = ET.parse(staged_path, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    protected = {joint.attrib['name']: joint for joint in tree.findall('joint')
                 if joint.attrib['name'] in CONTACT_JOINTS}
    if not bare_arms and protected.keys() != CONTACT_JOINTS:
        raise ValueError(f'Unexpected hand mount joints: {sorted(protected)}')
    for joint in protected.values():
        if joint.get('type') != 'fixed':
            raise ValueError(f'Expected fixed hand mount: {joint.attrib["name"]}')
        joint.set('dont_collapse', 'true')
    tree.write(staged_path, encoding='utf-8', xml_declaration=True)
    return tree


def finish_model(usd_path, tree, bare_arms):
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    bodies = {prim.GetName(): prim for prim in root.GetChildren() if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {prim.GetName(): prim for prim in root.GetChild('joints').GetChildren()
              if prim.IsA(UsdPhysics.RevoluteJoint)}
    expected_joints = {joint.attrib['name'] for joint in tree.findall('joint') if joint.get('type') == 'revolute'}
    expected_bodies = {'column'} | {
        joint.find('child').attrib['link'] for joint in tree.findall('joint')
        if joint.get('type') == 'revolute' or joint.get('dont_collapse') == 'true'
    }
    if joints.keys() != expected_joints or bodies.keys() != expected_bodies:
        raise ValueError(f'Unexpected articulation: bodies={sorted(bodies)}, joints={sorted(joints)}')
    for prim in bodies.values():
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
        geometry = Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
        if not any(child.HasAPI(UsdPhysics.CollisionAPI) for child in geometry):
            raise ValueError(f'Missing collision geometry on {prim.GetPath()}')

    mimic_joints = tree.findall('joint[mimic]')
    if len(mimic_joints) != (0 if bare_arms else 20):
        raise ValueError(f'Unexpected mimic count: {len(mimic_joints)}')
    for joint in mimic_joints:
        mimic = joint.find('mimic')
        follower = joints[joint.attrib['name']]
        reference = joints[mimic.attrib['joint']]
        follower_axis = 'rot' + UsdPhysics.RevoluteJoint(follower).GetAxisAttr().Get()
        reference_axis = 'rot' + UsdPhysics.RevoluteJoint(reference).GetAxisAttr().Get()
        api = PhysxSchema.PhysxMimicJointAPI.Apply(follower, follower_axis)
        api.CreateReferenceJointRel().SetTargets([reference.GetPath()])
        api.CreateReferenceJointAxisAttr(reference_axis)
        # PhysX enforces q_follower + gearing * q_reference + offset = 0.
        api.CreateGearingAttr(-float(mimic.get('multiplier', '1')))
        api.CreateOffsetAttr(-float(mimic.get('offset', '0')))
    stage.GetRootLayer().Save()
    return dict(
        root=str(root.GetPath()), rigid_bodies=sorted(bodies), revolute_joints=sorted(joints),
        mimic_joints=[joint.attrib['name'] for joint in mimic_joints],
    )


def convert(cache, bare_arms):
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    output = cache / 'assets/robot/usd/lab'
    if bare_arms:
        output /= 'bare'
    urdf_path = output / 'robot.urdf'
    tree = stage_model(cache / SOURCE_MODEL, urdf_path, bare_arms)
    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path), usd_dir=str(output), usd_file_name='robot.usd',
        force_usd_conversion=True, fix_base=True, merge_fixed_joints=True, make_instanceable=False,
        self_collision=False, collider_type='convex_hull', convert_mimic_joints_to_normal_joints=False,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type='force', gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.),
        ),
    )
    path = Path(UrdfConverter(cfg).usd_path)
    manifest = finish_model(path, tree, bare_arms)
    manifest.update(dexgym_commit=REVISION, bare_arms=bare_arms)
    (output / 'asset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared {path} with {len(manifest["rigid_bodies"])} rigid bodies and '
          f'{len(manifest["revolute_joints"])} revolute joints', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--bare-arms', action='store_true', help='Prepare the bare-arm reference for gravity checks')
    args = parser.parse_args()
    cache = args.cache.resolve()
    checkout_inputs(cache)
    sys.path.insert(0, str(cache))

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device='cpu').app
    try:
        convert(cache, args.bare_arms)
    except BaseException:
        # Kit's fast shutdown can exit the process before Python reports the error.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    app.close()


if __name__ == '__main__':
    main()
