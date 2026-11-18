"""Replay frozen SideMove actors on the original Push/Open holdout and count native milestones."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def measure(args):
    import torch
    from ar5.tasks.side_move.joint.bootstrap import guards, unguard
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.ppo import IndependentBundle
    from ar5.tasks.side_move.joint.runner import load_banks, atomic_json
    from ar5.tasks.side_move.joint.state import capture
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
    from ar5.tasks.side_move.joint.supermimic.networks import Bundle

    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    manifest = saved['manifest']
    payload, receipt = load_banks(ROOT / 'assets/reset_banks/SideMoveJointSideHold-v2.pt')
    if manifest['bank_sha256'] != receipt['bank_sha256']:
        raise ValueError('The checkpoint must use the same native reset bank')
    torch.manual_seed(args.seed)
    if args.per_stage < 1:
        raise ValueError('Specify at least one fixture per stage')
    per_stage = min(args.per_stage, payload['holdout'].shape[1])
    n = 2 * per_stage
    env = JointEnv(n, args.device, args.seed, holding_ready=payload['holding_ready'])
    ids = torch.arange(n, device=env.device)
    stages = ids // per_stage
    generator = torch.Generator().manual_seed(args.seed)
    fixtures = torch.cat([pool[torch.randperm(len(pool), generator=generator)[:per_stage]] for pool in payload['holdout'][:2]])
    env.restore(fixtures, ids, stages)
    initial = capture(env.base, ids).detach().cpu()
    is_wm = 'agent' in saved
    if is_wm:
        adapter = Adapter(env.base.ids, env.base.limits, env.scale)
        policy = Bundle(adapter, env.ready, env.initial_std, manifest['config']['seed'], manifest['config']['amp']).to(env.device)
        policy.load_state_dict(saved['agent']['bundle'])
    else:
        policy = IndependentBundle(env.observation_dim, env.ready, env.scale, env.initial_std,
                                   compact_actor=manifest.get('compact_actor', False)).to(env.device)
        policy.load_state_dict(saved['model'])
    alive = torch.ones_like(ids, dtype=torch.bool)
    wins, failures, timeouts = [torch.zeros_like(alive) for _ in range(3)]
    seen, failed_for = {}, {}
    max_push = torch.zeros(n, device=env.device)
    max_dwell = torch.zeros_like(ids)
    original, attempts = guards(env)
    try:
        with torch.no_grad():
            for _ in range(int(env.max_steps[:2].max())):
                s = env.state()
                if is_wm:
                    act = policy.act_frame(adapter.capture(env, s), torch.ones_like(max_push), deterministic=True)
                else:
                    act = policy.act(env.observation(s), torch.ones_like(max_push), deterministic=True)[0]
                act[~alive] = env.base.targets[~alive] / env.scale[stages[~alive]]
                _, won, failed, timeout, info = env.advance(act)
                s = info['state']
                edge = (s['com_edge'] >= .008) & (s['com_edge'] < .065)
                supported = (s['bottom_load'][:, 1] > .10 * s['weight']) & (s['finger_count'][:, 1] >= 1)
                slow = (s['speed'] < .08) & (s['spin'] < .5)
                safe = (s['body_force'] < 2.) & (s['arm_table_force'] < 2.)
                pose = (s['tilt'] < .14) & (s['center_height_error'].abs() < .035)
                pose &= (s['x_error'].abs() < .045) & (s['yaw'].abs() < .18)
                milestones = dict(push_contact=env.base.had_push, receive_contact=env.base.had_receive,
                    edge_band=edge, edge_with_support=edge & supported, edge_with_alignment=edge & pose,
                    edge_slow=edge & slow, edge_supported_and_aligned=edge & supported & pose,
                    edge_supported_and_slow=edge & supported & slow, edge_supported_slow_and_safe=edge & supported & slow & safe,
                    right_lowered=s['right_down'] > .010, left_gap=s['left_gap'] > .018,
                    rolled=s['roll'] > .04, natural_open=env.opened,
                    bilateral_after_open=env.opened & (s['bottom_load'] > s['weight'][:, None] * s['pos'].new_tensor([.07, .10])).all(-1),
                    left_support_after_open=env.opened & (s['bottom_load'][:, 0] > .07 * s['weight']),
                    right_support_after_open=env.opened & (s['bottom_load'][:, 1] > .10 * s['weight']),
                    eligible=info['gate'])
                for name, value in milestones.items():
                    if name not in seen:
                        seen[name] = torch.zeros_like(alive)
                    seen[name] |= alive & value
                max_push = torch.where(alive, torch.maximum(max_push, env.start_pos[:, 1] - s['pos'][:, 1]), max_push)
                max_dwell = torch.where(alive, torch.maximum(max_dwell, env.base.dwell), max_dwell)
                wins |= alive & won & ~failed
                # Native failure predicates can overlap on the terminal sample.
                q = env.base.robot.data.joint_pos[:, env.base.ids]
                table, pos = s['table_pos'], s['pos']
                causes = dict(nonfinite=~torch.isfinite(env.base.robot.data.joint_pos).all(-1) | ~torch.isfinite(pos).all(-1),
                    joint_limit=((q < env.base.limits[:, 0] - .15) | (q > env.base.limits[:, 1] + .15)).any(-1),
                    below_table=pos[:, 2] < s['height'] - .09, tilt=s['tilt'] > .55,
                    outside_x=(pos[:, 0] < table[:, 0] - .3525) | (pos[:, 0] > table[:, 0] + .0975),
                    outside_y=(pos[:, 1] < table[:, 1] - .55) | (pos[:, 1] > table[:, 1] + .12),
                    linear_speed=s['speed'] > 2., angular_speed=s['spin'] > 8.)
                for name, value in causes.items():
                    if name not in failed_for:
                        failed_for[name] = torch.zeros_like(alive)
                    failed_for[name] |= alive & failed & value
                failures |= alive & failed
                timeouts |= alive & timeout & ~won & ~failed
                alive &= ~(won | failed | timeout)
                if not alive.any():
                    break
    finally:
        unguard(env, original)
    if alive.any() or attempts:
        raise RuntimeError('Incomplete diagnostic or unexpected explicit object write')
    report = dict(iteration=saved['iteration'], checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  seed=args.seed, bank_sha256=receipt['bank_sha256'],
                  fixture_sha256=hashlib.sha256(fixtures.contiguous().numpy().tobytes()).hexdigest(),
                  initial_physics_sha256=hashlib.sha256(initial.contiguous().numpy().tobytes()).hexdigest(),
                  object_write_attempts=len(attempts), stages={})
    for k, names in enumerate((('push_contact', 'receive_contact', 'edge_band', 'edge_with_support', 'edge_with_alignment',
                               'edge_slow', 'edge_supported_and_aligned', 'edge_supported_and_slow',
                               'edge_supported_slow_and_safe', 'eligible'),
                               ('right_lowered', 'left_gap', 'rolled', 'natural_open', 'left_support_after_open', 'right_support_after_open', 'bilateral_after_open', 'eligible'))):
        mask = stages == k
        row = dict(starts=per_stage, successes=int(wins[mask].sum()), failures=int(failures[mask].sum()),
                   timeouts=int(timeouts[mask].sum()), ever={name:int(seen[name][mask].sum()) for name in names},
                   maximum_dwell=int(max_dwell[mask].max()),
                   failure_predicates={name:int(value[mask].sum()) for name,value in failed_for.items()})
        attributed = torch.stack(list(failed_for.values())).any(0)
        row['unattributed_failures'] = int((failures & ~attributed)[mask].sum())
        if k == 0:
            row['median_peak_forward_mm'] = float(1000 * max_push[mask].median())
        report['stages'][('push','open')[k]] = row
    atomic_json(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--per-stage', type=int, default=512)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args)
    try:
        measure(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
