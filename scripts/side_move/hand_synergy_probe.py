"""Independent native-physics hand research; never changes a training run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/side_move/robust_v4')]
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--num-envs', type=int, default=32)
p.add_argument('--seed', type=int, default=2026113001)
p.add_argument('--mode', choices=['collect', 'search', 'fixture'], default='collect')
p.add_argument('--source', type=Path)
p.add_argument('--rounds', type=int, default=4)
p.add_argument('--start-stage', type=int, choices=[1, 2], default=2)
p.add_argument('--fixture-pose', choices=['axis-aligned', 'axis-native', 'reachable', 'measured-left'], default='axis-aligned')
p.add_argument('--fixture-preload', action='store_true')
p.add_argument('--fit-pad-plane', action='store_true')
p.add_argument('--force-balance', action='store_true')
p.add_argument('--policy-arms', action='store_true')
p.add_argument('--common-low', type=float, default=.38)
p.add_argument('--common-high', type=float, default=.72)
p.add_argument('--pad-gap', type=float, default=.006)
p.add_argument('--thumb-tucked', action='store_true')
p.add_argument('--achieved-reference', action='store_true')
p.add_argument('--finger-jitter', type=float, default=.025)
p.add_argument('--fixed-preload', type=float)
p.add_argument('--target-balance-sweep', action='store_true')
p.add_argument('--source-offset', type=int, default=0)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
if (a.output/'provenance.json').exists():
    raise FileExistsError(f'Preserve the existing experiment; choose a new output directory: {a.output}')
app = AppLauncher(a)

try:
    import torch
    from ar5.tasks.side_move.joint import runner
    from ar5.tasks.side_move.joint.state import capture, unpack, pack
    from ar5.tasks.side_move.joint.ppo import IndependentBundle
    from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol
    from ar5.tasks.side_move.robust.gentle import install as install_gentle
    from ar5.tasks.side_move.stage1_probe.scene import contact_points
    from ar5.tasks.side_move.hand_synergy import finger_support, support_quality
    from ar5.tasks.side_move.joint.bootstrap import guards, unguard
    from align_lift_side_reward import install

    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    install()
    a.output.mkdir(parents=True, exist_ok=True)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = dict(saved['manifest']['config'], lab_root='.migration-cache/dexgym-lab')
    payload, receipt = runner.load_banks(ROOT/cfg['bank_path'])
    env, payload, _ = runner.setup_environment(cfg, payload, a.num_envs, a.device)
    b = env.base
    model = IndependentBundle(165, env.ready, env.scale, env.initial_std, a.seed).to(a.device)
    model.load_state_dict(saved['model'])
    install_parent_protocol(env, torch.load(ROOT/'artifacts/robust_v4/parent-replay.pt', map_location='cpu', weights_only=False))
    if saved['manifest'].get('gentle_motion'):
        install_gentle(env, saved['manifest']['gentle_motion'])
    for policy, ceiling in zip(model.policies, saved['ppo']['noise_ceiling']):
        policy.noise_ceiling_factor = ceiling
    active_names = [b.robot.joint_names[i] for i in b.ids]
    columns = torch.tensor([[active_names.index(f'{s}_hand_Joint{i}') for i in range(2, 6)] for s in 'LR'], device=a.device)
    q_columns = torch.tensor([[b.robot.joint_names.index(f'{s}_hand_Joint{i}') for i in range(2, 6)] for s in 'LR'], device=a.device)
    provenance = dict(checkpoint=str(a.checkpoint), checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        iteration=saved['iteration'], seed=a.seed, num_envs=a.num_envs, physics_dt=b.physics_dt, control_dt=.02,
        model_sha256=b.lab.fingerprints(), finger_names=[[f'{s}_hand_Joint{i}' for i in range(2, 6)] for s in 'LR'],
        scope='exploratory development trajectories, qualified pregrasp starts; no from-home or held-out generalization claim',
        support_definition='Each long finger upward underside normal >1% box weight, dominant share <55%, hand total >7% weight',
        gentle_motion=saved['manifest'].get('gentle_motion'))
    provenance.update(mode=a.mode, start_stage=a.start_stage, rounds=a.rounds,
        fixture_pose=a.fixture_pose, fixture_preload=a.fixture_preload, fit_pad_plane=a.fit_pad_plane, force_balance=a.force_balance, policy_arms=a.policy_arms,
        common_range=[a.common_low, a.common_high], pad_gap=a.pad_gap, thumb_tucked=a.thumb_tucked,
        achieved_reference=a.achieved_reference, finger_jitter=a.finger_jitter,
        fixed_preload=a.fixed_preload, target_balance_sweep=a.target_balance_sweep,
        source_offset=a.source_offset,
        probe_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        support_source_sha256=hashlib.sha256((ROOT/'ar5/tasks/side_move/hand_synergy.py').read_bytes()).hexdigest())
    runner.atomic_json(a.output/'provenance.json', provenance)

    @torch.no_grad()
    def measurement(s):
        points, forces = contact_points(b.scene['box_contact'], env.num_envs, b.physics_dt)
        loads = finger_support(points, forces, b.box.data.root_pos_w, s['R'])
        assert torch.allclose(loads.sum(-1), s['bottom_load'], atol=2e-4), 'Contact filter mismatch'
        quality = support_quality(loads, s['weight'])
        stable = (s['clearance'] > .035) & (s['platform_load'] < .05*s['weight'])
        stable &= (s['speed'] < .12) & (s['spin'] < .7) & (s['tilt'] < .35)
        stable &= (s['body_force'] < 2) & (s['arm_table_force'] < 2) & (s['hand_table_force'].sum(-1) < 3)
        return dict(load_N=loads, q=b.robot.data.joint_pos[:, q_columns], target=b.targets[:, columns],
                    qualified=quality['qualified'] & stable[:, None], count=quality['count'],
                    dominant_share=quality['dominant_share'], effective_fingers=quality['effective_fingers'],
                    clearance=s['clearance'], speed=s['speed'], tilt=s['tilt'], weight=s['weight'],
                    platform_load=s['platform_load'], palm_load=s['palm_load'], thumb_side_load=s['thumb_side_load'])

    @torch.no_grad()
    def collect():
        data = torch.load(ROOT/'artifacts/robust_v4/workspace-v1/development/starts.pt', map_location='cpu', weights_only=False)
        pool = torch.tensor([i for i, m in enumerate(data['metadata']) if m['level'] == 6])
        ix = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(a.seed))[:a.num_envs]]
        assert len(ix) == a.num_envs
        ids = torch.arange(env.num_envs, device=a.device)
        env.restore(data['states'][ix], ids, torch.zeros_like(ids))
        alive = torch.ones(env.num_envs, device=a.device, dtype=torch.bool)
        wins = torch.zeros_like(alive)
        entered = [env.num_envs, 0, 0, 0]
        completions = [0]*4
        records, handoffs = [], []
        original, attempted = guards(env)
        try:
            for step in range(1800):
                stage = env.stage.clone()
                s = env.state()
                action = model.act(env.observation(s), env.noise_factor(s), deterministic=True)[0]
                action[~alive] = b.targets[~alive]/env.scale[env.stage[~alive]]
                _, success, failed, timeout, info = env.advance(action)
                sample = measurement(info['state'])
                sample.update(stage=stage, alive=alive.clone(), step=torch.full_like(stage, step))
                records.append({k: v.detach().cpu() for k, v in sample.items()})
                current = alive & success & ~failed
                for k in range(4):
                    completions[k] += int((current & (stage == k)).sum())
                for k in range(3):
                    selected = (current & (stage == k)).nonzero().flatten()
                    if len(selected):
                        physical = capture(b, selected)
                        servo = b.servo.capture(selected).detach().cpu()
                        handoffs.append(dict(stage=k+1, lane=selected.cpu(), source_index=ix[selected.cpu()], state=physical, servo=servo))
                        env.enter(selected, torch.full_like(selected, k+1))
                        assert torch.equal(physical, capture(b, selected))
                        entered[k+1] += len(selected)
                final = current & (stage == 3)
                wins |= final
                alive &= ~(failed | timeout | final)
                if step % 100 == 0:
                    print('HAND_COLLECT', step, completions, int(alive.sum()), flush=True)
                if not alive.any():
                    break
        finally:
            unguard(env, original)
        trace = {k: torch.stack([r[k] for r in records]) for k in records[0]}
        torch.save(dict(provenance=provenance, source_indices=ix, source_metadata=[data['metadata'][i] for i in ix],
                        trace=trace, handoffs=handoffs, wins=wins.cpu()), a.output/'trajectories.pt')
        summary = dict(candidates=env.num_envs, successes=int(wins.sum()), entered=entered, completions=completions,
                       object_write_attempts=len(attempted), stages={})
        for k in range(4):
            mask = trace['alive'] & (trace['stage'] == k)
            row = dict(samples=int(mask.sum()))
            for side, name in enumerate(['left', 'right']):
                counts = trace['count'][..., side][mask]
                row[name] = dict(finger_count_histogram=[int((counts == n).sum()) for n in range(5)],
                    qualified_samples=int(trace['qualified'][..., side][mask].sum()),
                    mean_load_N=trace['load_N'][..., side, :][mask].mean(0).tolist(),
                    mean_target_rad=trace['target'][..., side, :][mask].mean(0).tolist())
            summary['stages'][str(k)] = row
        runner.atomic_json(a.output/'summary.json', summary)
        print('HAND_SUMMARY', json.dumps(summary), flush=True)

    @torch.no_grad()
    def search():
        source = torch.load(a.source, map_location='cpu', weights_only=False)
        entries = [h for h in source['handoffs'] if h['stage'] == a.start_stage]
        lanes = torch.cat([h['lane'] for h in entries])
        order = lanes.argsort()
        start = torch.cat([h['state'] for h in entries])[order]
        servo = torch.cat([h['servo'] for h in entries])[order]
        source_indices = torch.cat([h['source_index'] for h in entries])[order]
        # Entire source trajectories are split before searching/fitting.
        train_n = 4
        assert len(start) >= 12 and env.num_envs % train_n == 0
        train = start[:train_n]; train_servo = servo[:train_n]
        test = dict(states=start[train_n:], servo=servo[train_n:], source_indices=source_indices[train_n:], stage=a.start_stage)
        torch.save(test, a.output/'reserved-starts.pt')
        candidates = env.num_envs//train_n
        assert candidates >= 16
        generator = torch.Generator(device=a.device).manual_seed(a.seed+1)
        center = torch.full((4,), .6, device=a.device)
        spread = torch.full((4,), .25, device=a.device)
        ids = torch.arange(env.num_envs, device=a.device)
        repeat = torch.arange(env.num_envs)%train_n
        history = []
        for round_id in range(a.rounds):
            targets = (center+torch.randn(candidates, 4, device=a.device, generator=generator)*spread).clamp(.08, 1.35)
            targets[0] = center
            if round_id == 0:
                # Coordinated flexion sweeps, plus unconstrained four-joint
                # search; data, not a presumed synergy, determines the fit.
                for j, flex in enumerate([.25, .35, .45, .55, .65, .75, .85, .95], 1):
                    targets[j] = flex
            env.restore(train[repeat], ids, torch.full_like(ids, a.start_stage))
            b.servo.restore(ids, train_servo[repeat].to(a.device))
            begin = b.targets[:, columns[0]].clone()
            assigned = targets.repeat_interleave(train_n, 0)
            alive = torch.ones(env.num_envs, device=a.device, dtype=torch.bool)
            won = torch.zeros_like(alive)
            lifted = torch.zeros_like(alive)
            score = torch.zeros(env.num_envs, device=a.device)
            streak = torch.zeros(env.num_envs, device=a.device, dtype=torch.long)
            longest = streak.clone()
            count_qualified = streak.clone()
            records = []
            original, attempted = guards(env)
            try:
                for step in range(800):
                    stage = env.stage.clone(); s = env.state()
                    action = model.act(env.observation(s), env.noise_factor(s), deterministic=True)[0]
                    if a.start_stage == 2:
                        desired = begin+(assigned-begin)*min(1., (step+1)/30.)
                        apply = torch.ones_like(alive)
                    else:
                        # Preserve the physical gap-opening maneuver, then
                        # shape all fingers before their underside contact.
                        previous = b.targets[:, columns[0]]
                        desired = previous+(assigned-previous).clamp(-.03, .03)
                        apply = (stage >= 2) | env.opened
                    action[:, columns[0]] = torch.where(apply[:, None], desired/env.scale[stage][:, columns[0]], action[:, columns[0]])
                    action[~alive] = b.targets[~alive]/env.scale[stage[~alive]]
                    _, success, failed, timeout, info = env.advance(action)
                    sample = measurement(info['state'])
                    sample.update(stage=stage, alive=alive.clone(), step=torch.full_like(stage, step))
                    records.append({k: v.detach().cpu() for k, v in sample.items()})
                    q = sample['qualified'][:, 0] & alive
                    streak = torch.where(q, streak+1, 0); longest = torch.maximum(longest, streak)
                    count_qualified += q
                    loads = sample['load_N'][:, 0]/sample['weight'][:, None]
                    # Actual shared support, not hand-pose similarity.
                    soft = (loads/.03).clamp(0, 1)
                    airborne = (sample['clearance']/.035).clamp(0, 1)
                    utility = (2*soft.amin(-1)+soft.mean(-1)+sample['effective_fingers'][:, 0]/4+2*q.float())*airborne
                    score += utility*alive/250
                    current = alive & success & ~failed
                    lifted |= current & (stage == 2)
                    for k in range(a.start_stage, 3):
                        selected = (current & (stage == k)).nonzero().flatten()
                        if len(selected):
                            physical = capture(b, selected)
                            env.enter(selected, torch.full_like(selected, k+1))
                            assert torch.equal(physical, capture(b, selected))
                    final = current & (stage == 3); won |= final
                    alive &= ~(failed | timeout | final)
                    if step % 100 == 0:
                        print('HAND_SEARCH', round_id, step, 'lift', int(lifted.sum()), 'hold', int(won.sum()),
                              'four_finger_frames', int(count_qualified.sum()), 'longest', int(longest.max()), flush=True)
                    if not alive.any():
                        break
            finally:
                unguard(env, original)
            score += 2*won+lifted+2*(longest >= 25)
            candidate_score = score.reshape(candidates, train_n).mean(-1)
            elite = candidate_score.argsort(descending=True)[:max(4, candidates//5)]
            center = targets[elite].mean(0)
            spread = targets[elite].std(0).clamp(.045, .3)
            trace = {k: torch.stack([r[k] for r in records]) for k in records[0]}
            torch.save(dict(trace=trace, targets=targets.cpu(), source_indices=source_indices[:train_n],
                            wins=won.cpu(), longest_qualified=longest.cpu(), candidates_score=candidate_score.cpu()),
                       a.output/f'round-{round_id}.pt')
            row = dict(round=round_id, targets=targets.cpu().tolist(), scores=candidate_score.cpu().tolist(),
                       lift_count=lifted.reshape(candidates, train_n).sum(-1).cpu().tolist(),
                       hold_count=won.reshape(candidates, train_n).sum(-1).cpu().tolist(),
                       qualified_frames=count_qualified.reshape(candidates, train_n).sum(-1).cpu().tolist(),
                       longest_qualified=longest.reshape(candidates, train_n).cpu().tolist(),
                       next_center=center.cpu().tolist(), next_spread=spread.cpu().tolist(), object_write_attempts=len(attempted))
            history.append(row)
            runner.atomic_json(a.output/'summary.json', dict(start_stage=a.start_stage, train_source_indices=source_indices[:train_n].tolist(),
                reserved_source_indices=source_indices[train_n:].tolist(), rounds=history))
            print('HAND_SEARCH_ROUND', round_id, 'elite', elite.cpu().tolist(), 'center', center.cpu().tolist(), flush=True)

    @torch.no_grad()
    def fixture():
        """Propose grasp fixtures, settle under gravity, then physically lift.

        Initial hand poses are proposed with IK. They are NOT autonomous
        acquisitions and are NOT full-task successes. No writes/forces on
        the box are permitted after this single initialization per trial.
        """
        from isaaclab.utils.math import matrix_from_quat
        source = torch.load(a.source, map_location='cpu', weights_only=False)
        initial_stage = 2 if a.policy_arms else 3
        entries = [h for h in source['handoffs'] if h['stage'] == initial_stage]
        order = torch.cat([h['lane'] for h in entries]).argsort()
        starts = torch.cat([h['state'] for h in entries])[order]
        source_indices = torch.cat([h['source_index'] for h in entries])[order]
        starts = starts[a.source_offset:a.source_offset+4]
        source_indices = source_indices[a.source_offset:a.source_offset+4]
        assert len(starts) == 4, 'Four distinct source trajectories required'
        generator = torch.Generator(device=a.device).manual_seed(a.seed+42)
        ids = torch.arange(env.num_envs, device=a.device)
        repeat = torch.arange(env.num_envs)%4
        states = unpack(starts[:4][repeat].to(a.device))
        q = states['q']; states['qd'].zero_(); states['box'][:, 7:].zero_()
        config_id = torch.arange(env.num_envs, device=a.device)//4
        nconfigs = env.num_envs//4
        common = torch.linspace(a.common_low, a.common_high, nconfigs, device=a.device)[config_id]
        four = common[:, None].repeat(1, 4)
        four[:, 3] -= .08
        # Independent finger perturbations allow a later dimensionality test
        # instead of constructing data already confined to a 2-D plane.
        perturb = torch.randn(nconfigs, 4, device=a.device, generator=generator)*a.finger_jitter
        perturb[::4] = 0.
        four += perturb[config_id]
        preload = (.025+.025*(config_id%3)).float()
        if a.fixed_preload is not None:
            preload.fill_(a.fixed_preload)
        rotation = matrix_from_quat(states['box'][:, 3:7])
        center = states['box'][:, :3]
        # Approximate distal-pad kinematics, followed by real physics.
        tip_z = .103+.0319*common.cos()+.034414*(2*common).cos()+.020*(3*common).cos()
        tip_y = .0319*common.sin()+.034414*(2*common).sin()+.020*(3*common).sin()
        offset_z = tip_z-.0625-a.pad_gap
        offset_y = .320+tip_y-.012
        ik_valid = torch.ones(env.num_envs, device=a.device, dtype=torch.bool)
        arm_paths = []
        ik_errors = []
        arm_biases = []
        for hand in range(2):
            import copy
            kin = copy.copy(b.arms[hand])
            if a.fixture_pose in ('axis-native', 'reachable', 'measured-left'):
                # Match the native implicit controller's actual limits.
                kin.lower = b.servo.low[hand*7:hand*7+7]+.01
                kin.upper = b.servo.high[hand*7:hand*7+7]-.01
            arm_ids = b.arm_ids[hand*7:hand*7+7]
            arm_cols = b.arm_columns[hand*7:hand*7+7]
            arm_bias = (states['target'][:, arm_cols]-q[:, arm_ids]).clamp(-.15, .15) if a.fixture_preload or a.fixture_pose == 'measured-left' else torch.zeros_like(q[:, arm_ids])
            arm_biases.append(arm_bias)
            relative = torch.stack((torch.zeros_like(common), offset_y*(1 if hand == 0 else -1), offset_z), -1)
            position = center+(rotation@relative[..., None]).squeeze(-1)
            hook = torch.diag(common.new_tensor([-1., 1., -1.] if hand == 0 else [1., -1., -1.]))
            orient = rotation@hook
            if a.fixture_pose == 'reachable':
                actual, _ = kin.fk_jac(q[:, arm_ids])
                # Preserve the arm's existing wrist heading, while leveling
                # the line of finger roots with the box underside.
                local = rotation.transpose(1, 2)@actual[:, :3, :3]
                x_axis = local[:, :, 0].clone(); x_axis[:, 2] = 0.
                x_axis /= x_axis.norm(dim=-1, keepdim=True)
                z_axis = torch.zeros_like(x_axis); z_axis[:, 2] = -1.
                y_axis = torch.cross(z_axis, x_axis, dim=-1)
                orient = rotation@torch.stack((x_axis, y_axis, z_axis), -1)
                pad_goal = torch.stack((torch.zeros_like(common), torch.full_like(common, .308*(1 if hand == 0 else -1)),
                                       torch.full_like(common, -.0625-a.pad_gap)), -1)
                pad_local = torch.stack((torch.zeros_like(common), -tip_y, tip_z), -1)
                position = center+(rotation@pad_goal[..., None]).squeeze(-1)-(orient@pad_local[..., None]).squeeze(-1)
            if a.fixture_pose == 'measured-left':
                actual, _ = kin.fk_jac(q[:, arm_ids])
                position, orient = actual[:, :3, 3].clone(), actual[:, :3, :3].clone()
                solved = q[:, arm_ids].clone()
                error = torch.zeros_like(common)
            else:
                solved, error = kin.solve(q[:, arm_ids], position, orient, iterations=120)
            actual, _ = kin.fk_jac(solved)
            angle_error = (actual[:, :3, :3]-orient).square().sum((1, 2)).sqrt()
            if a.achieved_reference:
                # A different, explicitly labeled proposal protocol: use
                # the FK-realized pose as the fixture, not the requested
                # Cartesian pose. Still require accurate subsequent lift IK
                # and all original physical/force checks. Never rewrite the
                # old requested-pose qualification results.
                position, orient = actual[:, :3, 3].clone(), actual[:, :3, :3].clone()
                ik_valid &= torch.isfinite(solved).all(-1)
            else:
                ik_valid &= (error < .003) & (angle_error < .04)
            ik_errors.append(torch.stack((error, angle_error), -1).cpu())
            q[:, arm_ids] = solved
            states['target'][:, arm_cols] = solved+arm_bias
            if a.fit_pad_plane and hand == 0:
                import xml.etree.ElementTree as ET
                from ar5.tasks.side_move.joint.lab_retarget import _origin
                joints = {j.get('name'): j for j in ET.parse(b.lab.urdf).getroot().findall('joint')}
                grid = torch.linspace(.03, 1.25, 245, device=a.device)
                pads = []
                for finger in range(2, 6):
                    transform = torch.eye(4, device=a.device).expand(len(grid), 4, 4).clone()
                    for tag in [str(finger), str(finger)+'2', str(finger)+'3']:
                        joint = joints['L_hand_Joint'+tag]
                        transform = transform@_origin(joint).to(device=a.device, dtype=torch.float32)
                        rotation_q = torch.eye(4, device=a.device).expand(len(grid), 4, 4).clone()
                        rotation_q[:, 0, 0] = rotation_q[:, 1, 1] = grid.cos()
                        rotation_q[:, 0, 1] = -grid.sin(); rotation_q[:, 1, 0] = grid.sin()
                        transform = transform@rotation_q
                    pads.append(transform[:, :3, 3]+transform[:, :3, 1]*.020)
                pads = torch.stack(pads, 1)
                relative_R = rotation.transpose(1, 2)@orient
                relative_p = (rotation.transpose(1, 2)@(position-center)[..., None]).squeeze(-1)
                pad_positions = torch.einsum('nij,gfj->ngfi', relative_R, pads)+relative_p[:, None, None]
                plane = -.0625-torch.linspace(.003, .014, nconfigs, device=a.device)[config_id]
                distance = (pad_positions[..., 2]-plane[:, None, None]).abs()
                distance += (pad_positions[..., 1] > .319).float()
                selected = distance.argmin(1)
                four = grid[selected]
                # Small independent probes distinguish fitting to actual
                # successful grasps from a hard-coded rank-two dataset.
                four += perturb[config_id]*.15
                four.clamp_(.03, 1.25)
            if a.fixture_pose != 'measured-left' or hand == 0:
                q[:, q_columns[hand]] = four
                states['target'][:, columns[hand]] = (four+preload[:, None]).clamp(0, 1.57)
            if a.thumb_tucked:
                for thumb_joint, value in [(0, 0.), (1, .85)]:
                    name = f'{"LR"[hand]}_hand_Joint{thumb_joint}'
                    q[:, b.robot.joint_names.index(name)] = value
                    states['target'][:, active_names.index(name)] = value
            path = [solved]
            for j in range(1, 21):
                goal = position+position.new_tensor([0., 0., .06])*j/20
                next_q, err = kin.solve(path[-1], goal, orient, iterations=20)
                if not a.policy_arms:
                    ik_valid &= err < .003
                path.append(next_q)
            arm_paths.append(torch.stack(path))
        for mimic in b.lab.mimics:
            q[:, b.robot.joint_names.index(mimic['name'])] = q[:, b.robot.joint_names.index(mimic['parent'])]*mimic['mult']+mimic['offset']
        latent = None
        if a.target_balance_sweep:
            from ar5.tasks.side_move.hand_synergy import coordinated_basis, decode
            assert nconfigs == 32 and a.fixture_pose == 'axis-native'
            curl = torch.linspace(-.015, .015, 8, device=a.device)[config_id%8]
            balance = torch.linspace(-.01, .02, 4, device=a.device)[config_id//8]
            latent = 2*torch.stack((curl, balance), -1)
            mean = states['target'][0, columns[0]].clone()
            assert torch.allclose(states['target'][:, columns[0]], mean[None].expand(env.num_envs, -1)), 'Fixed starting command required for an exact 2-D test'
            basis = coordinated_basis(device=a.device)
            states['target'][:, columns[0]] = decode(latent, mean, basis, b.limits[columns[0], 0], b.limits[columns[0], 1])
            torch.save(dict(mean=mean.cpu(), basis=basis.cpu(), latent=latent.cpu(),
                            joint_names=provenance['finger_names'][0], kind='Interpretable two-axis hypothesis; physical validation required'),
                       a.output/'decoder.pt')
        env.restore(pack(states).cpu(), ids, torch.full_like(ids, initial_stage))
        records = []; initial_height = None
        physical_valid = ik_valid.clone()
        load_average = torch.zeros(env.num_envs, 4, device=a.device)
        balanced_target = b.targets[:, columns[0]].clone()
        balance_origin = balanced_target.clone()
        balance_gain = common.new_tensor([.04, .08, .12, .20])[config_id%4]
        per_finger_fraction = common.new_tensor([.08, .12])[config_id%2]
        policy_alive = ik_valid.clone()
        policy_wins = torch.zeros_like(policy_alive)
        policy_lifted = policy_wins.clone()
        initial_height = env.state()['pos'][:, 2].clone() if a.policy_arms else None
        original, attempted = guards(env)
        try:
            total_steps = 650 if a.force_balance else 400
            settle_steps = 200 if a.force_balance else 75
            for step in range(total_steps):
                old_stage = env.stage.clone()
                # A force-feedback teacher changes only native joint targets.
                # It is an exploratory demonstrator, not a deployed policy.
                if a.force_balance and not a.policy_arms:
                    b.targets[:, columns[0]] = balanced_target
                u = max(0., min(20., (step-settle_steps)/100*20))
                j = min(19, int(u)); fraction = u-j
                for hand in range(2):
                    arm_cols = b.arm_columns[hand*7:hand*7+7]
                    if not a.policy_arms:
                        b.targets[:, arm_cols] = arm_paths[hand][j]*(1-fraction)+arm_paths[hand][j+1]*fraction+arm_biases[hand]
                if a.policy_arms:
                    before = env.state()
                    action = model.act(env.observation(before), env.noise_factor(before), deterministic=True)[0]
                    action[:, columns[0]] = balanced_target/env.scale[env.stage][:, columns[0]]
                    action[~policy_alive] = b.targets[~policy_alive]/env.scale[env.stage[~policy_alive]]
                    _, success, failed, timeout, info = env.advance(action)
                    s = info['state']
                else:
                    b.physics(); s = env.state()
                physical_valid &= torch.isfinite(b.robot.data.joint_pos).all(-1) & torch.isfinite(s['pos']).all(-1)
                actual_q = b.robot.data.joint_pos[:, b.ids]
                physical_valid &= ((actual_q >= b.limits[:, 0]-.15) & (actual_q <= b.limits[:, 1]+.15)).all(-1)
                physical_valid &= (s['speed'] < 2.) & (s['spin'] < 8.) & (s['tilt'] < .75)
                physical_valid &= (s['pos']-center).norm(dim=-1) < .4
                if step == settle_steps-1 and not a.policy_arms:
                    initial_height = s['pos'][:, 2].clone()
                sample = measurement(s)
                if a.force_balance:
                    load_average = .8*load_average+.2*sample['load_N'][:, 0]
                    requested = per_finger_fraction[:, None]*s['weight'][:, None]
                    change = (.02*balance_gain[:, None]*(requested-load_average)).clamp(-.008, .008)
                    balanced_target = (balanced_target+change).clamp(balance_origin-.25, balance_origin+.25).clamp(.03, 1.25)
                sample.update(stage=old_stage, alive=physical_valid.clone() & policy_alive, step=torch.full_like(ids, step),
                              box_height=s['pos'][:, 2], body_force=s['body_force'], hand_table_force=s['hand_table_force'],
                              palms=s['palms'], palm_R=s['palm_R'], box_R=s['R'], box_position=s['pos'],
                              arm_target_error=b.targets[:, b.arm_columns]-b.robot.data.joint_pos[:, b.arm_ids])
                records.append({k: v.detach().cpu() for k, v in sample.items()})
                if a.policy_arms:
                    current = policy_alive & success & ~failed
                    policy_lifted |= current & (old_stage == 2)
                    selected = (current & (old_stage == 2)).nonzero().flatten()
                    if len(selected):
                        previous = capture(b, selected)
                        env.enter(selected, torch.full_like(selected, 3))
                        assert torch.equal(previous, capture(b, selected))
                    final = current & (old_stage == 3)
                    policy_wins |= final
                    policy_alive &= ~(failed | timeout | final)
                if step % 100 == 0:
                    print('HAND_FIXTURE', step, 'IK', int(ik_valid.sum()), 'four_left', int(sample['qualified'][:, 0].sum()),
                          'four_both', int(sample['qualified'].all(-1).sum()), 'policy_lift', int(policy_lifted.sum()),
                          'policy_hold', int(policy_wins.sum()), flush=True)
                if a.policy_arms and not policy_alive.any():
                    break
        finally:
            unguard(env, original)
        trace = {k: torch.stack([r[k] for r in records]) for k in records[0]}
        gain = trace['box_height'][-1]-initial_height.cpu()
        retention = trace['qualified'][-150:].float().mean(0)
        valid = physical_valid.cpu() & (gain > .045) & (trace['clearance'][-150:].amin(0) > .035)
        if a.policy_arms:
            hold = trace['alive'] & (trace['stage'] == 3)
            retention = (trace['qualified']*hold[..., None]).sum(0)/hold.sum(0)[:, None].clamp_min(1)
            valid = policy_wins.cpu() & (gain > .045)
        qualified_left = valid & (retention[:, 0] >= .95)
        qualified_both = valid & (retention.amin(-1) >= .95)
        torch.save(dict(trace=trace, initial_states=pack(states).cpu(), config_id=config_id.cpu(), four=four.cpu(),
                        preload=preload.cpu(), ik_valid=ik_valid.cpu(), ik_errors=ik_errors, source_indices=source_indices[:4],
                        qualified_left=qualified_left, qualified_both=qualified_both, gain=gain, retention=retention,
                        physical_valid=physical_valid.cpu(), final_states=capture(b, ids),
                        final_servo=b.servo.capture(ids).detach().cpu(), latent=None if latent is None else latent.cpu()),
                   a.output/'fixtures.pt')
        summary = dict(scope=('Conditional proposed grasp, then original Lift/Hold policies with hand teacher' if a.policy_arms else
                       f'Conditional proposed grasp fixtures; settle {settle_steps*.02:.1f}s then commanded 6cm physical lift, not autonomous acquisition'),
                       force_balance_teacher=a.force_balance, candidates=env.num_envs, ik_valid=int(ik_valid.sum()), left_qualified=int(qualified_left.sum()),
                       policy_arms=a.policy_arms, policy_lifted=int(policy_lifted.sum()), policy_hold_completed=int(policy_wins.sum()),
                       both_qualified=int(qualified_both.sum()), object_write_attempts=len(attempted),
                       maximum_left_qualified_fraction=float(retention[:, 0].max()),
                       gain_m=gain.tolist(), retention=retention.tolist(), four=four.cpu().tolist(),
                       source_indices=source_indices[:4].tolist())
        runner.atomic_json(a.output/'summary.json', summary)
        print('HAND_FIXTURE_SUMMARY', {k: v for k, v in summary.items() if k not in ('gain_m', 'retention', 'four')}, flush=True)

    {'collect': collect, 'search': search, 'fixture': fixture}[a.mode]()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
