"""Servo and arm-only gravity for the fixed DexGym lab assembly."""

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch


SIDES = ("L", "R")
ARM_NAMES = tuple(f"{side}_joint{axis}" for side in SIDES for axis in range(1, 8))
SERVO_DT = 0.001
POLICY_DT = 0.020
SUBSTEPS = round(POLICY_DT / SERVO_DT)
SOFT_MARGIN = math.radians(5)
LAG_LIMIT = 0.12
TORQUE_RISE_TIME = 0.10


def _vector(element, name):
    values = "0 0 0" if element is None else element.get(name, "0 0 0")
    return tuple(float(value) for value in values.split())


def _rotation(origin):
    roll, pitch, yaw = _vector(origin, "rpy")
    sr, sp, sy = math.sin(roll), math.sin(pitch), math.sin(yaw)
    cr, cp, cy = math.cos(roll), math.cos(pitch), math.cos(yaw)
    # URDF fixed-axis roll/pitch/yaw uses Rz(yaw) @ Ry(pitch) @ Rx(roll).
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


class BareArmGravity:
    """Compute gravity compensation for only the seven moving arm links per side."""

    def __init__(self, model, joints, *, device, dtype):
        def tensor(values):
            return torch.tensor(values, device=device, dtype=dtype)

        incoming = {joint.find("child").get("link"): joint for joint in model.findall("joint")}
        links = {link.get("name"): link for link in model.findall("link")}
        joint_axes, translations, rotations = [], [], []
        masses, centers, base_gravity = [], [], []
        for side in SIDES:
            arm = [joints[f"{side}_joint{index}"] for index in range(1, 8)]
            base = arm[0].find("parent").get("link")
            world_from_base = tensor(((1, 0, 0), (0, 1, 0), (0, 0, 1)))
            while base in incoming:
                mount = incoming[base]
                if mount.get("type") != "fixed":
                    raise ValueError("Arm gravity requires a fixed stand")
                world_from_base = tensor(_rotation(mount.find("origin"))) @ world_from_base
                base = mount.find("parent").get("link")
            base_gravity.append(world_from_base.T @ tensor((0.0, 0.0, -9.81)))

            for index, joint in enumerate(arm):
                child = joint.find("child").get("link")
                if joint.get("type") != "revolute" or child != f"{side}_arm_link{index + 1}":
                    raise ValueError("Unexpected DexGym arm chain")
                if index and joint.find("parent").get("link") != f"{side}_arm_link{index}":
                    raise ValueError("DexGym arm joints must form a serial chain")
                origin = joint.find("origin")
                inertia = links[child].find("inertial")
                joint_axes.append(_vector(joint.find("axis"), "xyz"))
                translations.append(_vector(origin, "xyz"))
                rotations.append(_rotation(origin))
                masses.append(float(inertia.find("mass").get("value")))
                centers.append(_vector(inertia.find("origin"), "xyz"))

        axes = tensor(joint_axes).reshape(2, 7, 3)
        self.axes = axes / axes.norm(dim=-1, keepdim=True)
        self.base_gravity = torch.stack(base_gravity)
        mass = tensor(masses).reshape(2, 7)
        self.first_moment = mass[..., None] * tensor(centers).reshape(2, 7, 3)
        suffix_mass = mass.flip(1).cumsum(1).flip(1)
        self.first_moment[:, :-1] += suffix_mass[:, 1:, None] * tensor(translations).reshape(2, 7, 3)[:, 1:]

        # Fold the constant URDF rotations into Rodrigues' formula once.
        x, y, z = self.axes.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(2, 7, 3, 3)
        fixed = tensor(rotations).reshape(2, 7, 3, 3)
        self.sin_term = fixed @ skew
        self.cos_term = -(self.sin_term @ skew)
        self.constant = fixed - self.cos_term

    def __call__(self, q):
        angle = q.reshape(-1, 2, 7, 1, 1)
        rotations = self.constant + self.sin_term * angle.sin() + self.cos_term * angle.cos()
        gravity = self.base_gravity.expand(len(q), -1, -1)
        local_gravity = []
        for rotation in rotations.unbind(2):
            gravity = (rotation.transpose(-2, -1) @ gravity[..., None]).squeeze(-1)
            local_gravity.append(gravity)

        # Sum each downstream subtree's mass-weighted offset in its joint frame.
        moment = self.first_moment[:, -1].expand(len(q), -1, -1)
        moments = [moment]
        for index in range(5, -1, -1):
            moment = self.first_moment[:, index] + (rotations[:, :, index + 1] @ moment[..., None]).squeeze(-1)
            moments.append(moment)

        moment_vectors = torch.stack(moments[::-1], dim=2)
        accelerations = torch.stack(local_gravity, dim=2)
        gravity_torque = (torch.linalg.cross(moment_vectors, accelerations) * self.axes).sum(-1)
        return -gravity_torque.flatten(1)


class LabArmServo:
    """20 substeps of effort control for each 50 Hz absolute arm target."""

    def __init__(self, num_envs, device, urdf_path, pd_report_path, *, max_speed=None,
                 gain_profile="warehouse", dtype=torch.float32):
        def tensor(values):
            return torch.as_tensor(values, device=device, dtype=dtype)

        model = ET.parse(urdf_path).getroot()
        joints = {joint.get("name"): joint for joint in model.findall("joint")}
        limits = [joints[name].find("limit") for name in ARM_NAMES]
        self.low = tensor([float(limit.get("lower")) for limit in limits]) + SOFT_MARGIN
        self.high = tensor([float(limit.get("upper")) for limit in limits]) - SOFT_MARGIN
        self.effort_limit = tensor([float(limit.get("effort")) for limit in limits])
        self.speed = tensor([float(limit.get("velocity")) for limit in limits])
        if max_speed is not None:
            cap = tensor(max_speed)
            if cap.shape not in ((), self.speed.shape) or not torch.all(torch.isfinite(cap) & (cap > 0)):
                raise ValueError("Arm speed cap must be one or fourteen finite positive values")
            self.speed = torch.minimum(self.speed, cap)

        report = json.loads(Path(pd_report_path).read_text())
        if tuple(report["arms"]) != ARM_NAMES:
            raise ValueError("PD report joint order differs from DexGym's arm order")
        profiles = report["profiles"]
        gains = profiles["warehouse" if gain_profile == "sidemove" else gain_profile]
        self.base_kp = tensor(gains["kp_nm_rad"])
        self.base_kd = tensor(gains["kd_nm_s_rad"])
        if gain_profile == "sidemove":
            # Use the warehouse stiffness with damping scaled from the fitted assembly's inertia.
            fitted = profiles["candidate"]
            self.base_kd = tensor(fitted["kd_nm_s_rad"]) * (self.base_kp / tensor(fitted["kp_nm_rad"])).sqrt()
        self.kp = self.base_kp.repeat(num_envs, 1)
        self.kd = self.base_kd.repeat(num_envs, 1)
        self.max_delta = self.speed * SERVO_DT
        self.max_torque_delta = self.effort_limit * (SERVO_DT / TORQUE_RISE_TIME)
        self.gravity = BareArmGravity(model, joints, device=device, dtype=dtype)

        self.reference = torch.zeros((num_envs, len(ARM_NAMES)), device=device, dtype=dtype)
        self.start_reference = torch.zeros_like(self.reference)
        self.target = torch.zeros_like(self.reference)
        self.user_torque = torch.zeros_like(self.reference)
        self.substep_index = 0

    def reset(self, ids, q, kp_scale=None, kd_scale=None):
        """Initialize selected worlds from their measured positions and DR multipliers."""
        self.reference[ids] = torch.clamp(q, self.low, self.high)
        self.user_torque[ids] = 0
        self.kp[ids] = self.base_kp if kp_scale is None else kp_scale.reshape(-1, 1) * self.base_kp
        self.kd[ids] = self.base_kd if kd_scale is None else kd_scale.reshape(-1, 1) * self.base_kd

    def begin_tick(self, target):
        self.start_reference.copy_(self.reference)
        self.target.copy_(target)
        self.substep_index = 0

    def substep(self, q, dq):
        self.substep_index = min(self.substep_index + 1, SUBSTEPS)
        ramp = torch.lerp(self.start_reference, self.target, self.substep_index / SUBSTEPS)
        desired = torch.clamp(torch.clamp(ramp, q - LAG_LIMIT, q + LAG_LIMIT), self.low, self.high)
        delta = torch.clamp(desired - self.reference, -self.max_delta, self.max_delta)
        self.reference = torch.clamp(self.reference + delta, self.low, self.high)

        pd = self.kp * (self.reference - q) - self.kd * dq
        pd = torch.clamp(pd, -self.effort_limit, self.effort_limit)
        effort_delta = torch.clamp(pd - self.user_torque, -self.max_torque_delta, self.max_torque_delta)
        self.user_torque = self.user_torque + effort_delta
        total = self.user_torque + self.gravity(q)
        return torch.clamp(total, -self.effort_limit, self.effort_limit).nan_to_num()

    def capture(self, ids):
        """Save reference and user effort at a policy tick boundary."""
        return torch.cat((self.reference[ids], self.user_torque[ids]), dim=-1)

    def restore(self, ids, state):
        """Restore after resetting the selected worlds' gains, before the next tick."""
        reference, effort = state.split(len(ARM_NAMES), dim=-1)
        self.reference[ids] = reference
        self.user_torque[ids] = effort


class LabImplicitServo(LabArmServo):
    """DexGym 2026-11-26 implicit baseline: references at 200 Hz, native PD.

    The retained explicit servo above is the deployable 1 kHz host PD. Its
    torque slew is not claimed to be reproduced by PhysX's implicit drive.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.low -= SOFT_MARGIN
        self.high += SOFT_MARGIN
        self.max_delta = self.speed * .005
        self.gravity = lambda q: torch.zeros_like(q)

    def substep(self, q, dq):
        self.substep_index = min(self.substep_index + 1, 4)
        ramp = torch.lerp(self.start_reference, self.target, self.substep_index / 4)
        desired = torch.clamp(torch.clamp(ramp, q-LAG_LIMIT, q+LAG_LIMIT),self.low,self.high)
        self.reference = torch.clamp(self.reference+(desired-self.reference).clamp(-self.max_delta,self.max_delta),self.low,self.high)
        # Diagnostic only; the engine computes the actual implicit drive effort.
        self.user_torque = (self.kp*(self.reference-q)-self.kd*dq).clamp(-self.effort_limit,self.effort_limit)
        return self.reference
