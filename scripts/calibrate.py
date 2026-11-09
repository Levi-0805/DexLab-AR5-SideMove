"""Derive ready poses and per-joint exploration from the delivered AR5 geometry.

MuJoCo is used for FK/Jacobians only, never to train a teacher or generate resets.
Run after importing the user archive into assets/ar5.
"""
import json
import sys
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "assets/ar5"
model = mujoco.MjModel.from_xml_path(str(source / "models/scene.xml"))
data = mujoco.MjData(model)
info = json.loads((source / "models/joint_config.json").read_text())
for name, q in info["keyframes"]["home"].items():
    data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q
ready = {}
scales, sigmas, levers = [], [], []
report = {}
for side, sign in [("L", 1), ("R", -1)]:
    joints = [f"{side}_joint{i}" for i in range(1, 8)]
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
    qad = model.jnt_qposadr[jids]
    dofs = model.jnt_dofadr[jids]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_B06_base_link")
    # 5cm XY + 15deg yaw + tilted-box envelope requires >21cm side
    # clearance before including the palm shell. Keep the reset collision-free.
    target = np.array([.275, sign * .25, .49])
    # Finger +Z faces forwards, palm -Y faces the box; fingers curl inward.
    rotation = np.column_stack(([0, 0, -sign], [0, sign, 0], [1, 0, 0]))
    seed = data.qpos[qad].copy()
    def residual(q):
        data.qpos[qad] = q
        mujoco.mj_forward(model, data)
        angular = Rotation.from_matrix(rotation.T @ data.xmat[bid].reshape(3, 3)).as_rotvec()
        return np.r_[10 * (data.xpos[bid] - target), angular, .015 * (q - seed)]
    solution = least_squares(residual, seed, bounds=(model.jnt_range[jids, 0]+.005, model.jnt_range[jids, 1]-.005), max_nfev=1000)
    residual(solution.x)
    for name, value in zip(joints, solution.x): ready[name] = float(value)
    # Translation sensitivity at palm center, with orientation sensitivity at
    # an 8cm finger contact lever. This also handles wrist rotation axes.
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    point = data.xpos[bid] + rotation @ np.array([0, -.012, .075])
    mujoco.mj_jac(model, data, jp, jr, point, bid)
    effective = np.sqrt((jp[:, dofs]**2).sum(0) + .08**2 * (jr[:, dofs]**2).sum(0))
    # Unit raw action represents a 20cm contact-space displacement in the
    # local linearization. Absolute targets can exceed raw +/-1.
    scale = np.clip(.20 / effective, .25, 1.8)
    sigma_rad = np.clip(.010 / effective, .012, .10)
    arm_segment_lengths = []
    for k in range(1, 8):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ar5_link{k}")
        arm_segment_lengths.append(float(np.linalg.norm(model.body_pos[b])))
    report[side] = dict(base_position_m=data.xpos[bid].tolist(), target_m=target.tolist(),
                        rotation_error_rad=float(np.linalg.norm(residual(solution.x)[3:6])),
                        link_origin_lengths_m=arm_segment_lengths,
                        effective_contact_lever_m=effective.tolist(), initial_arm_sigma_rad=sigma_rad.tolist())
    scales.extend(scale.tolist()); sigmas.extend((sigma_rad / scale).tolist()); levers.extend(effective.tolist())
    for k in range(6): ready[f"{side}_B06_Joint{k}"] = .05
    hand_scale = [.40, .30, .45, .45, .45, .45]
    scales.extend(hand_scale)
    sigmas.extend((np.array([.045, .035, .05, .05, .05, .05]) / hand_scale).tolist())
    levers.extend([.05, .065, .085, .09, .085, .07])
    assert np.linalg.norm(data.xpos[bid] - target) < .002, report[side]
layout = dict(task="SmallBoxHolding", box_size_m=[.21, .255, .185], box_mass_kg=.2,
              table_top_m=.38, box_center_m=[.40, 0, .4725], goal_center_m=[.40, 0, .5725],
              ready=ready, action_scale=scales, initial_std=sigmas, calibration=report,
              nominal_control_hz=50, physics_hz=300,
              action_semantics="q_target = clamp(model_zero + action_scale * raw_action, joint_limits); model_zero = 0")
(ROOT / "configs/SmallBoxHolding.json").write_text(json.dumps(layout, indent=2)+"\n")
print(json.dumps(report, indent=2))
