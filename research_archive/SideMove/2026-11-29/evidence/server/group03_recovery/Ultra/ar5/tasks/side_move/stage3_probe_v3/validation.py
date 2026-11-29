"""Verify exact handoff restoration and reward signals, without a teacher."""
import json
import torch
from . import logic
from .bank import STATE_KEYS


def reset_errors(env):
    ids = torch.arange(env.num_envs, device=env.device)
    actual = env.capture(ids)
    index = env.bank_index.cpu()
    expected = {k: env.endpoint_states[k][index] for k in STATE_KEYS}
    return {k: float((actual[k]-expected[k]).abs().max()) for k in STATE_KEYS}


def require_exact_reset(env):
    errors = reset_errors(env)
    for k, error in errors.items():
        tolerance = 5e-5 if k in ('box', 'table') else 2e-6
        if error > tolerance:
            raise AssertionError(f'{k}: handoff reset changed source data by {error}')
    return errors


def summary(s):
    keys = ('pos', 'table_pos', 'clearance', 'left_gap', 'com_edge', 'tilt', 'speed', 'spin',
            'palm_load', 'bottom_load', 'platform_load', 'body_force', 'arm_table_force',
            'hand_table_force', 'reach', 'thumb_clearance', 'wrist_margin')
    return {k: dict(mean=s[k].float().mean(0).tolist(), min=s[k].amin(0).tolist(), max=s[k].amax(0).tolist())
            for k in keys}


@torch.no_grad()
def validate(env, output, sweep=False):
    env.reset(env.seed)
    errors = require_exact_reset(env)
    certificate = env.endpoint_payload['stage2_proof']
    ids = env.bank_index.cpu()
    assert certificate['terminal_gate'][ids].all() and certificate['opened'][ids].all()
    env.physics(6)
    initial = env.state()
    static = logic.initial_gate(initial)
    if not static.all():
        raise AssertionError(f'Actual terminal hold failed necessary Stage2 checks: {int(static.sum())}/{env.num_envs}')
    targets = env.targets.clone()
    q_start = env.robot.data.joint_pos[:, env.ids].clone()
    initial['command_limit_excess'] = torch.zeros_like(targets)
    flag = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    _, base_terms = logic.reward(initial, env.robot.data.joint_vel[:, env.ids], flag, flag)
    initial_stats = summary(initial)
    attempted = []

    def forbidden(*args, **kwargs):
        attempted.append(True)
        raise RuntimeError('Object assistance forbidden after the handoff')

    for name in ('write_root_pose_to_sim', 'write_root_state_to_sim',
                 'write_root_velocity_to_sim', 'set_external_force_and_torque'):
        setattr(env.box, name, forbidden)
    group = torch.arange(env.num_envs, device=env.device) % 4
    thumb_delta = targets.new_tensor([0., .15, .35, .35])[group]
    start_fk = [kin.fk_jac(targets[:, i*13:i*13+7])[0] for i, kin in enumerate(env.arms)]
    success = flag.clone()
    failed = flag.clone()
    for step in range(60):
        u = min(1., (step+1)/35.)
        u = u*u*(3.-2.*u)
        command = targets.clone()
        command[:, 8] += thumb_delta*u
        command[:, 21] += thumb_delta*u
        for side, kin in enumerate(env.arms):
            sl = slice(side*13, side*13+7)
            goal = start_fk[side][:, :3, 3].clone()
            goal[:, 2] += .020*u*(group == 3)
            command[:, sl], _ = kin.solve(env.targets[:, sl], goal, start_fk[side][:, :3, :3], iterations=8)
        _, _, _, info = env.step(command/env.scale, auto_reset=False)
        success |= info['success'] & ~failed
        failed |= info['failed']
    final = env.state()
    final['command_limit_excess'] = torch.zeros_like(targets)
    _, final_terms = logic.reward(final, env.robot.data.joint_vel[:, env.ids], flag, flag)
    groups = []
    for g in range(4):
        use = group == g
        groups.append(dict(group=g, count=int(use.sum()), thumb_target_delta_rad=float(targets.new_tensor([0., .15, .35, .35])[g]),
            initial_thumb_clearance_m=initial['thumb_clearance'][use].mean(0).tolist(),
            final_thumb_clearance_m=final['thumb_clearance'][use].mean(0).tolist(),
            initial_reward_terms={k:float(v[use].mean()) for k,v in base_terms.items()},
            final_reward_terms={k:float(v[use].mean()) for k,v in final_terms.items()},
            final_palm_N=final['palm_load'][use].mean(0).tolist(), final_bottom_N=final['bottom_load'][use].mean(0).tolist()))
    receipt = dict(kind='Exact measured handoff integrity and native reward-signal checks', count=env.num_envs,
                   reset_max_errors=errors, stage2_complete_certificates=int(certificate['terminal_gate'][ids].sum()),
                   stage2_static_after_20ms=int(static.sum()), initial=initial_stats, probe_groups=groups,
                   probe_full_successes=int(success.sum()), probe_failures=int(failed.sum()),
                   box_state_or_force_writes=len(attempted),
                   scope='Probe commands are diagnostic only. No claim of a complete palm-and-lift feasible path or learned-policy success.')
    (output/'validation.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('HANDOFF VALIDATION', json.dumps(receipt), flush=True)
    return receipt
