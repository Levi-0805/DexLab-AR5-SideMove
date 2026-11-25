"""Encoder and host-servo signals shared by simulation and offline policy deployment."""
import json
import math
import xml.etree.ElementTree as ET

import torch
from dexgym import ROOT
from .workspace import CONFIG

SIDES = ("L", "R")
NAMES = tuple(f"{s}_joint{i}" for s in SIDES for i in range(1, 8))
ACTOR_DIM, CRITIC_DIM = 66, 68
POLICY_DT, SERVO_DT, LAG_LIMIT = .020, .001, .12
DISCOUNT = .995
SOFT_MARGIN = math.radians(json.loads(CONFIG.read_text())["joint_margin_deg"])
USD_PATH = ROOT / "assets/robot/usd/lab/bare/reach.usdc"


def contract():
    model = ET.parse(ROOT / "assets/robot/lab/robot.urdf")
    joints = {j.get("name"): j.find("limit") for j in model.findall("joint")}
    limits = {key: [float(joints[n].get(key)) for n in NAMES] for key in ("lower", "upper", "velocity", "effort")}
    design = json.loads(CONFIG.read_text())
    gains = json.loads((ROOT / "reports/lab_arm_pd_bare.json").read_text())
    if tuple(gains["arms"]) != NAMES:
        raise ValueError("PD calibration joint order differs from the reaching policy")
    sides = [design["sides"][s] for s in SIDES]
    return dict(**limits, ready=[v for side in sides for v in side["ready_q_rad"]],
                centers=[s["center_m"] for s in sides], nominal_quat=[s["reference_quat_wxyz"] for s in sides],
                kp=gains["profiles"]["candidate"]["kp_nm_rad"], kd=gains["profiles"]["candidate"]["kd_nm_s_rad"])


def effective_speeds(rated, controller=None):
    """Read two ordered 7-axis caps from the controller profile when available."""
    if controller is None:
        return rated
    cap = torch.as_tensor(controller, device=rated.device, dtype=rated.dtype)
    if cap.shape != rated.shape or not bool(torch.all(torch.isfinite(cap) & (cap > 0))):
        raise ValueError("controller speeds must be 14 finite positive values in rad/s, L then R")
    return torch.minimum(rated, cap)


def limited_position_target(previous: torch.Tensor, measured: torch.Tensor, target: torch.Tensor,
                            max_delta: torch.Tensor, low: torch.Tensor, high: torch.Tensor,
                            lag_limit: float) -> torch.Tensor:
    """Approach an absolute target while bounding per-axis travel, tracking lag and joint position."""
    desired = torch.clamp(torch.clamp(target, measured - lag_limit, measured + lag_limit), low, high)
    return torch.clamp(previous + torch.clamp(desired - previous, -max_delta, max_delta), low, high)


def user_torque(reference, q, dq, kp, kd, previous, cap, slew, dt=SERVO_DT):
    """This is the user-side torque. The ROKAE RT callback sends this quantity."""
    pd = torch.clamp(kp * (reference - q) - kd * dq, -cap, cap)
    return previous + torch.clamp(pd - previous, -slew * dt, slew * dt)


def rotate(q, v):
    cross = 2 * torch.linalg.cross(q[..., 1:], v)
    return v + q[..., :1] * cross + torch.linalg.cross(q[..., 1:], cross)


def relative_quaternion(a, b):
    """Scalar and vector parts of inv(a) * b for wxyz unit quaternions."""
    a = a.expand_as(b)
    scalar = (a * b).sum(dim=-1, keepdim=True)
    v = a[..., :1] * b[..., 1:] - b[..., :1] * a[..., 1:] - torch.linalg.cross(a[..., 1:], b[..., 1:])
    return scalar, v


def goal_xyz_rpy(goal, nominal_quat, rpy_limit_rad):
    """Stand-frame XYZ and normalized Euler components of R0.T @ R_goal."""
    scalar, vector = relative_quaternion(nominal_quat, goal[..., 3:])
    w = scalar.squeeze(-1)
    x, y, z = vector.unbind(-1)
    roll = torch.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = torch.asin((2 * (w*y - z*x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    rpy = torch.stack((roll, pitch, yaw), dim=-1)
    return torch.cat((goal[..., :3], rpy / rpy_limit_rad), dim=-1)


def pose_error(goal, tcp):
    """log(inv(goal) @ TCP), with wxyz quaternions and translation in metres."""
    a = goal[..., 3:]
    scalar, v = relative_quaternion(a, tcp[..., 3:])
    v = torch.where(scalar < 0, -v, v)
    s = v.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(s, scalar.abs())
    omega = v * torch.where(s > 1e-6, angle / s.clamp_min(1e-8), 2.0)
    translation = rotate(torch.cat((a[..., :1], -a[..., 1:]), -1), tcp[..., :3] - goal[..., :3])
    # SO(3) inverse left Jacobian, with its finite Taylor limit at zero.
    coeff = torch.where(angle < .03, 1/12 + angle.square()/720,
                        (1 - .5 * angle * (scalar.abs()/s.clamp_min(1e-8)))
                        / angle.square().clamp_min(1e-8))
    cross = torch.linalg.cross(omega, translation)
    linear = translation - .5 * cross + coeff * torch.linalg.cross(omega, cross)
    return torch.cat((linear, omega), dim=-1)


def actor_observation(q, dq, previous_target, goal, tcp, nominal_quat, rpy_limit_rad, speed):
    """The third block is the preceding 50 Hz policy output in radians."""
    goal_6d = goal_xyz_rpy(goal, nominal_quat, rpy_limit_rad)
    error = pose_error(goal, tcp)
    return torch.cat((q, dq / speed, previous_target, goal_6d.flatten(1), error.flatten(1)), dim=-1)


def tracking(error):
    distance = (error[..., :3].square().sum(-1) + .04 * error[..., 3:].square().sum(-1)).sqrt()
    score = .6 * (1 - (distance/.12).tanh()) + .4 * (1 - (distance/.020).tanh())
    return score, 1 - (distance/.10).tanh()


def progress_reward(previous_potential, potential, terminal):
    # Discounted potential shaping telescopes even if the robot waits before reversing direction.
    successor = torch.where(terminal[:, None], 0., potential)
    retreat = (potential - previous_potential).clamp_max(0)
    return .5 * (DISCOUNT * successor - previous_potential + retreat).mean(-1)
