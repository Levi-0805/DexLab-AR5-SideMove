"""Prepare CPU-retargeted SideMove start banks for the pinned DexGym lab model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ar5.tasks.side_move.joint.curriculum import FAMILIES
from ar5.tasks.side_move.joint.lab_retarget import LabRetargeter, _origin, lab_joint_names


LEGACY_JOINT_BANK = 'SideMoveJointSideHold-v2.pt'
LEGACY_PUSH_BANK = 'SideMovePushUltra-v1.pt'
JOINT_BANK = 'SideMoveJointSideHold-Lab.pt'
PUSH_BANK = 'SideMovePushUltra-Lab.pt'
LAB_URDF = Path('.migration-cache/dexgym-lab/assets/robot/lab/robot.urdf')
LAB_URDF_SHA256 = '8329344d92f6b98e7487757d3d73631993bd492c0cdab399eb0d10e965ca3009'


def _sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _read_bank(path, digest_field):
    receipt = json.loads(path.with_suffix('.json').read_text())
    if _sha256(path) != receipt[digest_field]:
        raise ValueError(f'Checksum mismatch for {path}')
    return torch.load(path, map_location='cpu', weights_only=True), receipt


def _check_hand_layout(kinematics, lab_urdf):
    legacy = json.loads(kinematics.read_text())['hands']
    lab = {joint.get('name'): joint for joint in ET.parse(lab_urdf).findall('joint')}
    mapping = {}
    for side, bodies in legacy.items():
        old_joints = {joint['name']: joint for chain in bodies.values() for joint in chain
                      if joint['name'].startswith(f'{side}_B06_Joint')}
        for old_name, old in old_joints.items():
            name, = lab_joint_names([old_name])
            new = lab[name]
            axis = [float(x) for x in new.find('axis').get('xyz').split()]
            limits = [float(new.find('limit').get(attr)) for attr in ('lower', 'upper')]
            if (axis != old['axis'] or limits != old['limits'] or not torch.allclose(
                    _origin(new), torch.tensor(old['T'], dtype=torch.float64), atol=1e-8, rtol=0.)):
                raise ValueError(f'Hand joint {name} has a new kinematic convention')
            follower = new.find('mimic')
            if (follower is None) != (old['mimic'] is None):
                raise ValueError(f'Hand joint {name} mimic mode changed')
            if follower is not None:
                reference, = lab_joint_names([old['mimic']['joint']])
                if follower.get('joint') != reference or any(
                        float(follower.get(key)) != float(old['mimic'][key]) for key in ('multiplier', 'offset')):
                    raise ValueError(f'Hand joint {name} coupling changed')
            mapping[old_name] = name
    if len(mapping) != 32:
        raise ValueError('Expected 16 kinematic hand channels per side, including mimics')


def _ready_rows(source, config_root):
    """Match each original initial target to a representative training-bank row."""
    targets = source['seeds'][:, :, 92:118]
    poses = [targets[0].median(dim=0).values]
    for stage in (2, 3):
        fixture = json.loads((config_root / f'SideMoveStage{stage}Seeds.json').read_text())['fixtures'][0]
        poses.append(torch.tensor(fixture['target']))
    rows = [int((targets[i] - pose).square().sum(-1).argmin()) for i, pose in enumerate(poses)]
    rows.append(source['holding_ready_source']['seed_index'])
    if not torch.equal(targets[3, rows[3]], torch.tensor(source['holding_ready'])):
        raise ValueError('Holding anchor in the source receipt differs from the measured seed')
    return rows


def _write_temporary(path, payload, receipt, digest_field):
    torch.save(payload, path)
    digest = _sha256(path)
    path.with_suffix('.json').write_text(json.dumps({**receipt, digest_field: digest}, indent=2) + '\n')
    return digest


def _transfer_groups(transfer, rows, groups):
    mapped = rows.clone()
    quality = {}
    for phase, ids in groups:
        mapped[ids], quality[phase] = transfer.transfer(phase, rows[ids])
        print(f'Retargeted {phase} ({len(rows[ids])} rows)', flush=True)
    return mapped, quality


def _stage_groups(bank, key):
    starts = bank[key]
    open_groups = bank['groups' if key == 'seeds' else 'holdout_groups'][1]
    hold_current = slice(None)
    hold_groups = ()
    if key == 'seeds':
        count = bank['provenance']['stage4_current_policy_terminals']
        hold_current = slice(0, count)
        hold_groups = (('hold_probe', slice(count, None)),)
    return (
        (('push', slice(None)),),
        (('open_generated', open_groups == 0), ('open_handoff', open_groups == 1)),
        (('lift', slice(None)),),
        (('hold', hold_current), *hold_groups),
    )


@torch.inference_mode()
def prepare(source_root, lab_urdf, output):
    input_root = source_root / 'assets/reset_banks'
    configs = source_root / 'configs'
    kinematics = configs / 'SidePivotKinematics.json'
    joint, joint_receipt = _read_bank(input_root / LEGACY_JOINT_BANK, 'bank_sha256')
    push, push_receipt = _read_bank(input_root / LEGACY_PUSH_BANK, 'sha256')
    if (joint['recipe'] != 'sidemove-joint-sidehold-v2' or not joint['validated'] or
            push['parent_bank_sha256'] != joint_receipt['bank_sha256'] or push['source_split'] != 'train'):
        raise ValueError('The source banks do not match the frozen SideMove Ultra recipe')
    urdf_hash = _sha256(lab_urdf)
    if urdf_hash != LAB_URDF_SHA256:
        raise ValueError(f'Expected the pinned DexGym lab robot.urdf, got SHA-256 {urdf_hash}')
    _check_hand_layout(kinematics, lab_urdf)
    joint_names = lab_joint_names(joint['joint_names'])
    lab_joints = {j.get('name') for j in ET.parse(lab_urdf).findall('joint') if j.get('type') != 'fixed'}
    if len(joint_names) != 46 or set(joint_names) != lab_joints:
        raise ValueError('Expected one-to-one mapping of the 46 source and lab joints')

    transfer = LabRetargeter(kinematics, lab_urdf, joint['joint_names'])
    transfer.calibrate('push', joint['seeds'][0])
    preceding = 'push'
    for family, phase in enumerate(FAMILIES):
        transfer.calibrate(phase, push['states'][push['family'] == family], preceding)
        preceding = phase
    training_groups = _stage_groups(joint, 'seeds')
    predecessors = (('receiver_support', 'receiver_support'), ('open_generated',), ('lift', 'lift'))
    for rows, groups, sources in zip(joint['seeds'][1:], training_groups[1:], predecessors, strict=True):
        for (phase, ids), predecessor in zip(groups, sources, strict=True):
            transfer.calibrate(phase, rows[ids], predecessor)
    diagnostic_groups = joint['stage4_diagnostic_groups']
    transfer.calibrate('hold_diagnostic', joint['stage4_diagnostic_starts'][diagnostic_groups == 0], 'lift')

    quality = {}
    mapped = {}
    for key in ('seeds', 'holdout'):
        groups = _stage_groups(joint, key)
        mapped[key], quality[key] = zip(*(_transfer_groups(transfer, rows, stage_groups)
                                          for rows, stage_groups in zip(joint[key], groups, strict=True)), strict=True)
        mapped[key] = torch.stack(mapped[key])
        print(f'Retargeted {key} {tuple(mapped[key].shape)}', flush=True)
    diagnostic_splits = (('hold_diagnostic', diagnostic_groups == 0), ('hold_probe', diagnostic_groups == 1))
    diagnostics, quality['stage4_diagnostic_starts'] = _transfer_groups(
        transfer, joint['stage4_diagnostic_starts'], diagnostic_splits)
    mapped_push = push['states'].clone()
    push_quality = {}
    for family, phase in enumerate(FAMILIES):
        ids = push['family'] == family
        mapped_push[ids], push_quality[phase] = transfer.transfer(phase, push['states'][ids])
        print(f'Retargeted Push curriculum {phase} ({int(ids.sum())} rows)', flush=True)

    ready_rows = _ready_rows(joint, configs)
    stage_ready = mapped['seeds'][torch.arange(4), ready_rows, 92:118].tolist()
    identification = dict(robot_model='dexgym-lab', urdf_sha256=urdf_hash, joint_names=joint_names,
                          kinematic_validated=True, physics_validated=False)
    source = dict(source_bank_sha256=joint_receipt['bank_sha256'], source_push_sha256=push_receipt['sha256'],
                  source_kinematics_sha256=_sha256(kinematics), method='palm pose and twist transfer',
                  stage_ready_source_rows=ready_rows)
    provenance = {**joint['provenance'], 'state_edits': 'Arm q, qd and position targets retargeted. '
                  'Hand, box and table states and domain parameters unchanged.'}
    new_joint = {**joint, **mapped, **identification, 'validated': False, 'provenance': provenance,
                 'stage4_diagnostic_starts': diagnostics, 'stage_ready': stage_ready,
                 'holding_ready': stage_ready[3], 'retarget_provenance': source}
    new_joint_receipt = {**joint_receipt, **identification, 'validated': False, 'provenance': provenance,
                         'stage_ready': stage_ready, 'holding_ready': stage_ready[3],
                         'retarget_provenance': source, 'retarget_quality': quality}

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix='.prepare-lab-') as directory:
        temp = Path(directory)
        parent_hash = _write_temporary(temp / JOINT_BANK, new_joint, new_joint_receipt, 'bank_sha256')
        new_push = {**push, **identification, 'states': mapped_push, 'parent_bank_sha256': parent_hash,
                    'retarget_provenance': source}
        new_push_receipt = {**push_receipt, **identification, 'parent_bank_sha256': parent_hash,
                            'retarget_provenance': source, 'retarget_quality': push_quality}
        _write_temporary(temp / PUSH_BANK, new_push, new_push_receipt, 'sha256')
        for file in temp.iterdir():
            file.replace(output / file.name)
    print(f'Wrote {output / JOINT_BANK} and {output / PUSH_BANK}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT.parent / 'DexLab-AR5')
    parser.add_argument('--urdf', type=Path, default=ROOT / LAB_URDF)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/sidemove/lab-inputs')
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    prepare(args.source_root, args.urdf, args.output)


if __name__ == '__main__':
    main()
