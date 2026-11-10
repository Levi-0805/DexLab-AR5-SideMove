"""Native, non-training contact and reachability measurements for lift probes."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, choices=(3, 4), default=3)
    parser.add_argument('--mode', choices=('observe', 'perturb', 'transfer'), default='observe')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--start-states', type=Path)
    parser.add_argument('--grip-reference', type=Path)
    parser.add_argument('--ik-seeds', type=Path)
    parser.add_argument('--command-reference', action='store_true')
    parser.add_argument('--feedback', action='store_true')
    parser.add_argument('--preload-mm', type=float, nargs='+', default=[0.])
    parser.add_argument('--num-envs', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20461111)
    parser.add_argument('--output', type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args)
    status = 0
    try:
        run(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)


def run(args):
    import hashlib
    import torch
    from ar5.tasks.side_move.lift_probe.env import LiftEnv
    from ar5.tasks.side_move.lift_probe.ppo import ActorCritic
    from ar5.tasks.side_move.lift_probe import logic
    from ar5.tasks.side_move.stage1_probe.scene import HAND_BODIES
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    env = LiftEnv(args.stage, args.num_envs, args.device, args.seed)
    ids = torch.arange(env.num_envs, device=env.device)
    initial = None
    if args.start_states:
        initial = torch.load(args.start_states, map_location='cpu', weights_only=False)
        n = len(initial['states']['q'])
        index = torch.arange(env.num_envs) % n
        env.restore({k: v[index] for k, v in initial['states'].items()}, ids)
        env.physics(60)
    else:
        env.physics(150)
    env.set_reference()
    if initial is not None:
        for name in ('start_pos', 'goal_pos', 'start_yaw'):
            getattr(env, name)[:] = initial['reference'][name][index].to(env.device)
    initial_state = env.state()
    model = None
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
        model = ActorCritic(env.observation_dim, env.ready/env.scale, env.initial_std).to(env.device)
        model.load_state_dict(payload['model'])
        model.noise_ceiling_factor = payload['noise_ceiling_factor']
        model.eval()
    else:
        payload = {}
    valid = logic.initial_gate(initial_state, args.stage) if initial is None else logic.motion_gate(initial_state, args.stage)
    forbidden_calls = []

    def forbid(*unused, **kwargs):
        forbidden_calls.append(True)
        raise RuntimeError('Object assistance forbidden in diagnostics')

    for name in ('write_root_pose_to_sim', 'write_root_state_to_sim',
                 'write_root_velocity_to_sim', 'set_external_force_and_torque'):
        setattr(env.box, name, forbid)
    command = env.targets.clone()
    target = command.clone()
    control = []
    if args.mode != 'observe':
        fk = [kin.fk_jac(command[:, i*13:i*13+7])[0] for i, kin in enumerate(env.arms)]
        if args.mode == 'perturb':
            # Inward translation and thumb clearance, each tested independently.
            options = [(d, thumb) for d in (0., .005, .010, .020, .030, .045)
                       for thumb in (None, .35, .65, 1.0)]
            for i in range(env.num_envs):
                d, thumb = options[i % len(options)]
                control.append(dict(inward_m=d, thumb_flexion_rad=thumb))
            inward = command.new_tensor([x['inward_m'] for x in control])
            goal = fk[1][:, :3, 3] + inward[:, None]*initial_state['R'][:, :, 1]
            solved, error = env.arms[1].solve(command[:, 13:20], goal, fk[1][:, :3, :3], iterations=100)
            target[:, 13:20] = solved
            for i, row in enumerate(control):
                if row['thumb_flexion_rad'] is not None:
                    target[i, 21] = row['thumb_flexion_rad']
            for i, row in enumerate(control):
                row['ik_position_error_m'] = float(error[i])
        else:
            reference = torch.load(args.grip_reference, map_location=env.device, weights_only=False)
            reference_position = reference['palm_local'][0].clone()
            reference_rotation = reference['palm_relative_rotation'][0].clone()
            if args.command_reference:
                from isaaclab.utils.math import matrix_from_quat
                box = reference['states']['box'][0]
                box_R = matrix_from_quat(box[3:7][None])[0]
                for side, kin in enumerate(env.arms):
                    T, _ = kin.fk_jac(reference['states']['target'][0:1, side*13:side*13+7])
                    reference_position[side] = box_R.T @ (T[0, :3, 3]-box[:3])
                    reference_rotation[side] = box_R.T @ T[0, :3, :3]
            local_positions = reference_position[None].repeat(env.num_envs, 1, 1)
            for i in range(env.num_envs):
                preload = args.preload_mm[i % len(args.preload_mm)]/1000.
                local_positions[i, 0, 1] -= preload
                local_positions[i, 1, 1] += preload
            # Transfer a measured successful grip relative to the current box.
            for side in range(2):
                local_pos = local_positions[:, side]
                local_R = reference_rotation[side]
                goal = initial_state['pos'] + torch.einsum('nij,nj->ni', initial_state['R'], local_pos)
                goal_R = initial_state['R'] @ local_R
                sl = slice(side*13, side*13+7)
                ik_seed = command[:, sl]
                if args.ik_seeds:
                    seed_data = json.loads(args.ik_seeds.read_text())
                    ik_seed = command.new_tensor(seed_data['L' if side==0 else 'R']['selected_q']).repeat(env.num_envs, 1)
                solved, error = env.arms[side].solve(ik_seed, goal, goal_R, iterations=160)
                target[:, sl] = solved
                target[:, side*13+7:side*13+13] = reference['states']['target'][0, side*13+7:side*13+13]
                if not control:
                    control = [dict(preload_mm=args.preload_mm[i % len(args.preload_mm)]) for i in range(env.num_envs)]
                for i, row in enumerate(control):
                    T, _ = env.arms[side].fk_jac(solved[i:i+1])
                    trace = (T[0, :3, :3]*goal_R[i]).sum()
                    angle = torch.acos(((trace-1)/2).clamp(-1, 1))
                    row[f'{side}_ik_position_error_m'] = float(error[i])
                    row[f'{side}_ik_rotation_error_rad'] = float(angle)
    records = []
    alive = valid.clone()
    successful = torch.zeros_like(valid)
    failed = torch.zeros_like(valid)
    max_dwell = env.age.clone()
    observation = env.observation(initial_state)
    steps = env.max_steps if args.mode == 'observe' else 200
    with torch.no_grad():
        for step in range(steps):
            if args.mode == 'observe':
                if model is None:
                    raise ValueError('observe requires a checkpoint')
                action = model.actor(observation)
            else:
                u = min(1., (step+1)/100.)
                u = u*u*(3-2*u)
                if args.mode == 'transfer' and args.feedback:
                    now = env.state()
                    for side, kin in enumerate(env.arms):
                        sl = slice(side*13, side*13+7)
                        goal = now['pos']+torch.einsum('nij,nj->ni', now['R'], local_positions[:, side])
                        goal = fk[side][:, :3, 3]+u*(goal-fk[side][:, :3, 3])
                        goal_R = now['R'] @ reference_rotation[side]
                        q, _ = kin.solve(env.targets[:, sl], goal, goal_R, iterations=16)
                        target[:, sl] = q
                    action = target.clone()/env.scale
                    for side in range(2):
                        sl = slice(side*13+7, side*13+13)
                        action[:, sl] = (command[:, sl]+u*(target[:, sl]-command[:, sl]))/env.scale[sl]
                else:
                    action = (command+(target-command)*u)/env.scale
            observation, reward, done, info = env.step(action, auto_reset=False)
            s = info['state']
            force = env.scene['box_contact'].data.force_matrix_w[:, 0]
            underneath, palms = logic.grip(s)
            frame = s['R']
            root_local = torch.einsum('nsi,nij->nsj', s['palms']-s['pos'][:, None], frame)
            raw_palm = force[:, [0, 17]].norm(dim=-1)
            row = dict(t=torch.full_like(s['clearance'], (step+1)*.02), alive=alive.clone(),
                       clearance=s['clearance'], speed=s['speed'], spin=s['spin'], tilt=s['tilt'],
                       body_force=s['body_force'], platform_load=s['platform_load'],
                       bottom_load=s['bottom_load'], palm_load=s['palm_load'], raw_palm_N=raw_palm,
                       thumb_wall=s['thumb_wall'], reach=s['reach'], palm_gap=s['palm_gap'],
                       root_local=root_local, hand_orientation_error=s['hand_orientation_error'],
                       underside=underneath, palms=palms, motion=logic.motion_gate(s, args.stage),
                       gate=logic.success_gate(s, args.stage),
                       each_palm=s['palm_load'] > .015*s['weight'][:, None],
                       right_body_force=force[:, 17:34].norm(dim=-1),
                       joint_margin=torch.minimum(env.robot.data.joint_pos[:, env.ids]-env.limits[:, 0],
                                                  env.limits[:, 1]-env.robot.data.joint_pos[:, env.ids]),
                       command_excess=(action*env.scale-env.targets).abs(),
                       reward=reward, **{f'reward_{k}': info['terms'][k] for k in ('object', 'grasp', 'stable', 'thumb_clearance')})
            records.append({k: v.detach().cpu() for k, v in row.items()})
            successful |= alive & info['success']
            failed |= alive & info['failed']
            max_dwell = torch.maximum(max_dwell, env.dwell)
            if args.mode == 'observe':
                alive &= ~done
                if not alive.any():
                    break
    arrays = {k: torch.stack([r[k] for r in records]) for k in records[0]}

    def statistics(mask):
        result = dict(samples=int(mask.sum()))
        for k, value in arrays.items():
            if k in ('alive', 't'):
                continue
            data = value[mask].float()
            if not len(data):
                continue
            result[k] = dict(mean=data.mean(0).tolist(), min=data.amin(0).tolist(),
                             max=data.amax(0).tolist(), p05=data.quantile(.05, dim=0).tolist(),
                             p50=data.quantile(.50, dim=0).tolist(), p95=data.quantile(.95, dim=0).tolist())
        return result

    final = env.state()
    captured = dict(states=env.capture(ids), reference={k: getattr(env, k).cpu() for k in ('start_pos', 'goal_pos', 'start_yaw')},
                    palm_local=torch.einsum('nsi,nij->nsj', final['palms']-final['pos'][:, None], final['R']).cpu(),
                    palm_relative_rotation=(final['R'][:, None].transpose(-1, -2)@final['palm_R']).cpu())
    torch.save(captured, args.output/'final-states.pt')
    torch.save(arrays, args.output/'measurements.pt')
    report = dict(stage=args.stage, mode=args.mode, seed=args.seed, count=env.num_envs,
                  checkpoint_iteration=payload.get('iteration'), qualified_initial=int(valid.sum()),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
                  full_successes=int(successful.sum()), failures=int(failed.sum()),
                  max_full_dwell_steps=max_dwell.tolist(), box_assistance_calls=len(forbidden_calls),
                  all=statistics(arrays['alive']), airborne=statistics(arrays['alive'] & (arrays['clearance']>.035)),
                  late=statistics(arrays['alive'] & (arrays['t']>=4. if args.mode=='observe' else arrays['t']>=3.)),
                  right_body_names=HAND_BODIES, active_joint_names=[env.robot.joint_names[i] for i in env.ids],
                  control=control)
    if model is not None:
        with torch.no_grad():
            report['final_std_rad']=(model.distribution(observation).stddev*env.scale).mean(0).tolist()
        report['noise_ceiling_factor']=model.noise_ceiling_factor
    (args.output/'diagnosis.json').write_text(json.dumps(report, indent=2)+'\n')
    print('DIAGNOSIS', json.dumps({k: report[k] for k in ('stage', 'mode', 'count', 'full_successes', 'failures')}), flush=True)


if __name__ == '__main__':
    main()
