"""Task-space transfer of the frozen SideMove starts to the DexGym lab arms."""

import json
import math
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import torch

from ar5.reference.kinematics import TensorArm
from .state import STATE_DIM


SIDES = ('L', 'R')
SERVO_MARGIN = math.radians(5.)
POSE_TOLERANCE = (0.002, math.radians(1.5))
RECEIVER_IDLE_TOLERANCE = (0.016, math.radians(12.))
ARM_SLICES = (slice(0, 7), slice(13, 20))
TARGET_START = 2 * 46


def _arm_names(side):
    return [f'{side}_joint{i}' for i in range(1, 8)]


def lab_joint_names(legacy_names):
    return [name.replace('_B06_', '_hand_') for name in legacy_names]


def _origin(joint):
    origin = joint.find('origin')
    pose = torch.eye(4, dtype=torch.float64)
    if origin is None:
        return pose
    roll, pitch, yaw = map(float, origin.get('rpy', '0 0 0').split())
    cr, cp, cy = map(math.cos, (roll, pitch, yaw))
    sr, sp, sy = map(math.sin, (roll, pitch, yaw))
    pose[:3, :3] = pose.new_tensor([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    pose[:3, 3] = pose.new_tensor(list(map(float, origin.get('xyz', '0 0 0').split())))
    return pose


def _arm(joints, side, margin, device, dtype):
    names = _arm_names(side)
    chain, limits = [], {}
    for name, transform, axis, joint_limits in joints:
        if name in names:
            chain.append((transform, names.index(name), axis, name))
            limits[name] = joint_limits
        else:
            if axis is not None:
                raise ValueError(f'Unexpected moving joint in {side} palm chain: {name}')
            chain.append((transform, None, None, name))
    lower, upper = zip(*(limits[name] for name in names), strict=True)
    result = TensorArm(SimpleNamespace(chain=chain, lo=lower, hi=upper), device, dtype)
    # The TensorArm solver includes its own 0.01 rad default margin.
    result.lower = torch.as_tensor(lower, device=device, dtype=dtype) + margin
    result.upper = torch.as_tensor(upper, device=device, dtype=dtype) - margin
    return result


def lab_arms(urdf_path, device='cpu', dtype=torch.float32, margin=SERVO_MARGIN):
    """Return FK and Jacobians in the actual left and right B06 palm link frames."""
    child_joints = {joint.find('child').get('link'): joint for joint in ET.parse(urdf_path).findall('joint')}
    arms = []
    for side in SIDES:
        joints = []
        child = f'{side}_hand_base_link'
        while child in child_joints:
            joint = child_joints[child]
            axis = None
            limits = None
            if joint.get('type') == 'revolute':
                axis = list(map(float, joint.find('axis').get('xyz').split()))
                limits = [float(joint.find('limit').get(name)) for name in ('lower', 'upper')]
            joints.append((joint.get('name'), _origin(joint), axis, limits))
            child = joint.find('parent').get('link')
        arms.append(_arm(reversed(joints), side, margin, device, dtype))
    return arms


def legacy_arms(path, device='cpu', dtype=torch.float32):
    model = json.loads(Path(path).read_text())
    return [_arm(((joint['name'], joint['T'], joint['axis'], joint['limits'])
                  for joint in model['arms'][side]), side, 0.01, device, dtype) for side in SIDES]


def _rotation_angle(actual, desired):
    cosine = ((actual * desired).sum((-1, -2)) - 1.) * 0.5
    return torch.acos(cosine.clamp(-1., 1.))


def pose_errors(arm, q, pose):
    actual, _ = arm.fk_jac(q)
    return (actual[:, :3, 3] - pose[:, :3, 3]).norm(dim=-1), _rotation_angle(actual[:, :3, :3], pose[:, :3, :3])


def _solve(arm, initial, pose, iterations):
    return arm.solve(initial.clamp(arm.lower, arm.upper), pose[:, :3, 3], pose[:, :3, :3], iterations=iterations)[0]


def _limits(phase, side):
    # Before the receiver contacts the box, favour the positive J5 branch it
    # will use in later stages. The alternative would hit a joint stop en route.
    if side == 'R' and phase in ('push', 'left_contact'):
        return RECEIVER_IDLE_TOLERANCE
    return POSE_TOLERANCE


def _valid(arm, solution, pose, phase, side):
    distance, angle = pose_errors(arm, solution, pose)
    linear_limit, angular_limit = _limits(phase, side)
    accepted = (distance <= linear_limit) & (angle <= angular_limit)
    if side == 'R':
        accepted &= solution[:, 4] > 0.
    return accepted, distance, angle


def _anchor(source_arm, lab_arm, source_q, phase, side, generator, preceding_lab=None):
    reference = source_q.median(dim=0).values[None]
    pose, _ = source_arm.fk_jac(reference)
    twist_guesses = reference.repeat(2, 1)
    twist_guesses[:, 4] += reference.new_tensor([math.pi / 2, -math.pi / 2])
    twist_guesses[:, 4] = torch.remainder(twist_guesses[:, 4] + math.pi, 2 * math.pi) - math.pi
    random = torch.lerp(lab_arm.lower, lab_arm.upper,
                        torch.rand(384, 7, generator=generator, dtype=reference.dtype))
    preferred = reference if preceding_lab is None else preceding_lab[None]
    starts = torch.cat((reference, preferred, twist_guesses, random))
    solutions = _solve(lab_arm, starts, pose.expand(len(starts), -1, -1), 110)
    accepted, distance, angle = _valid(lab_arm, solutions, pose, phase, side)
    if not accepted.any():
        best = (distance + .15 * angle).argmin()
        raise RuntimeError(f'{phase} {side} palm has no matched branch: {float(distance[best]):.4f} m, '
                           f'{math.degrees(float(angle[best])):.2f} deg')
    margin = torch.minimum(solutions - lab_arm.lower, lab_arm.upper - solutions)
    near_limit = (.13 - margin).clamp_min(0.).sum(dim=-1)
    score = (solutions - preferred).norm(dim=-1) + 3. * near_limit + 20. * distance + 3. * angle
    order = torch.argsort(score.masked_fill(~accepted, torch.inf))
    return reference, solutions[order[accepted[order]]]


def _retarget_arm(source_arm, lab_arm, positions, velocities, targets, seeds, phase, side):
    source_anchor, candidates = seeds
    reference = candidates[0].expand(len(positions), -1)
    pose, jac_old = source_arm.fk_jac(positions)
    q = _solve(lab_arm, reference + positions - source_anchor, pose, 24)
    accepted, distance, angle = _valid(lab_arm, q, pose, phase, side)
    # Solve only the stragglers. Keeping one anchor for most rows avoids large
    # changes in elbow configuration between nearly identical reset states.
    remaining = (~accepted).nonzero().flatten()
    for alternative in candidates[1:33]:
        if not len(remaining):
            break
        trial = _solve(lab_arm, alternative[None] + positions[remaining] - source_anchor,
                       pose[remaining], 40)
        valid, _, _ = _valid(lab_arm, trial, pose[remaining], phase, side)
        q[remaining[valid]] = trial[valid]
        remaining = remaining[~valid]
    accepted, distance, angle = _valid(lab_arm, q, pose, phase, side)
    if not accepted.all():
        raise RuntimeError(f'{phase} {side}: {int((~accepted).sum())} unmatched palm states out of {len(q)}. '
                           f'Maximum residual {float(distance.max()):.4f} m / '
                           f'{math.degrees(float(angle.max())):.2f} deg.')

    actual_pose, jac_lab = lab_arm.fk_jac(q)
    # Transport the old measured palm twist into the new redundant arm rather
    # than reusing old joint velocities at a different elbow configuration.
    desired_twist = (jac_old @ velocities[..., None]).squeeze(-1)
    jacobian = jac_lab.clone()
    jacobian[:, 3:] *= .20
    correction = desired_twist - (jac_lab @ velocities[..., None]).squeeze(-1)
    correction[:, 3:] *= .20
    transpose = jacobian.transpose(1, 2)
    system = jacobian @ transpose + 2e-5 * torch.eye(6, dtype=q.dtype, device=q.device)
    dq = velocities + (transpose @ torch.linalg.solve(system, correction[..., None])).squeeze(-1)
    dq = dq.clamp(-1.5, 1.5)

    # Apply the old command's local palm displacement to the migrated pose.
    # This retains the small measured-to-command error even at the idle right
    # receiver's approximate branch, avoiding a torque jump on restore.
    old_target, _ = source_arm.fk_jac(targets)
    goal = actual_pose.clone()
    goal[:, :3, 3] += old_target[:, :3, 3] - pose[:, :3, 3]
    rotation_delta = old_target[:, :3, :3] @ pose[:, :3, :3].transpose(-1, -2)
    goal[:, :3, :3] = rotation_delta @ goal[:, :3, :3]
    target = _solve(lab_arm, q + (targets - positions).clamp(-.25, .25), goal, 18)
    target_distance, target_angle = pose_errors(lab_arm, target, goal)
    twist_error = (desired_twist - (jac_lab @ dq[..., None]).squeeze(-1)).norm(dim=-1)
    return q, dq, target, torch.stack((distance, angle, target_distance, target_angle, twist_error))


def _statistics(measurements):
    fields = ('palm_position_m', 'palm_rotation_deg', 'command_displacement_m',
              'command_rotation_deg', 'palm_twist_residual')
    values = measurements * measurements.new_tensor([1., 180. / math.pi, 1., 180. / math.pi, 1.])[:, None]
    return {name: {'median': float(row.median()), 'p99': float(row.quantile(.99)), 'max': float(row.max())}
            for name, row in zip(fields, values, strict=True)}


class LabRetargeter:
    """Transfer inputs with the old 144-column schema and explicit model provenance."""

    def __init__(self, legacy_kinematics, lab_urdf, joint_names):
        self.source = legacy_arms(legacy_kinematics)
        self.lab = lab_arms(lab_urdf)
        self.joint_ids = [[joint_names.index(name) for name in _arm_names(side)] for side in SIDES]
        self.anchors = {}
        self.generator = torch.Generator().manual_seed(923158)

    def calibrate(self, phase, rows, preceding=None):
        self.anchors[phase] = [
            _anchor(source, lab, rows[:, indices], phase, side, self.generator,
                    None if preceding is None else self.anchors[preceding][i][1][0])
            for i, (side, source, lab, indices) in enumerate(zip(SIDES, self.source, self.lab, self.joint_ids, strict=True))
        ]

    @torch.inference_mode()
    def transfer(self, phase, rows):
        if rows.ndim != 2 or rows.shape[1] != STATE_DIM or not torch.isfinite(rows).all():
            raise ValueError(f'{phase} must have finite, {STATE_DIM}-column source rows')
        result = rows.clone()
        statistics = {}
        for i, (side, indices, arm_slice) in enumerate(zip(SIDES, self.joint_ids, ARM_SLICES, strict=True)):
            velocity_indices = [j + 46 for j in indices]
            target_slice = slice(TARGET_START + arm_slice.start, TARGET_START + arm_slice.stop)
            measurements = []
            for begin in range(0, len(rows), 1024):
                end = min(begin + 1024, len(rows))
                old = rows[begin:end]
                q, dq, target, errors = _retarget_arm(self.source[i], self.lab[i], old[:, indices],
                                                       old[:, velocity_indices], old[:, target_slice],
                                                       self.anchors[phase][i], phase, side)
                result[begin:end, indices] = q
                result[begin:end, velocity_indices] = dq
                result[begin:end, target_slice] = target
                measurements.append(errors)
            statistics[side] = _statistics(torch.cat(measurements, dim=1))
        return result, statistics
