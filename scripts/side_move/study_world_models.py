"""Fixed-data, equal-batch shared/private world-model ablation on the 4070.

Collect with the PRESERVED source which produced the frozen collector checkpoint.
Fit with the new source; no simulator, policy or critic update is used in fitting.
Native validation fixtures are never used for model statistics or fitting.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n'); temporary.replace(path)


def collect(args):
    import torch
    from ar5.tasks.side_move.joint.runner import load_banks
    from ar5.tasks.side_move.joint.bank import ResetBank
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.bootstrap import guards, unguard
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
    from ar5.tasks.side_move.joint.supermimic.agent import Agent
    from ar5.tasks.side_move.joint.supermimic.runner import make_record
    from ar5.tasks.side_move.joint.supermimic.networks import collection_noise
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    saved = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    cfg = saved['manifest']['config']; payload, receipt = load_banks(cfg['bank_path'])
    bank = ResetBank(payload['seeds'], payload['groups'], seed=args.seed)
    env = JointEnv(args.num_envs, args.device, args.seed, bank, payload['holding_ready'])
    adapter = Adapter(env.base.ids, env.base.limits, env.scale)
    agent = Agent(adapter, env.ready, env.initial_std, cfg, env.device)
    agent.load_state_dict(saved['agent'])
    teacher = None
    if args.ppo_collector:
        from ar5.tasks.side_move.joint.ppo import IndependentBundle
        frozen = torch.load(args.ppo_collector, map_location=args.device, weights_only=False)
        if frozen['manifest']['bank_sha256']!=receipt['bank_sha256']:
            raise ValueError('PPO collector uses a different reset bank')
        teacher = IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
        teacher.load_state_dict(frozen['model'])
    n = env.num_envs; train_worlds = int(n * .8)
    # Pairs interleave the deterministic/noisy cohorts for EVERY skill and split.
    stages = (torch.arange(n, device=env.device) // 2) % 4
    generator = torch.Generator().manual_seed(args.seed + 901)
    reset_counts = [0] * 4

    def reset(ids):
        states = torch.empty(len(ids), payload['seeds'].shape[-1])
        for k in range(4):
            for validation, pool in [(False, payload['seeds']), (True, payload['holdout'])]:
                mask = (stages[ids] == k) & ((ids >= train_worlds) == validation)
                count = int(mask.sum())
                if not count: continue
                ix = torch.randint(pool.shape[1], (count,), generator=generator)
                states[mask.cpu()] = pool[k, ix]; reset_counts[k] += count
        env.restore(states, ids, stages[ids])

    reset(torch.arange(n, device=env.device))
    records = []; boundaries = [0] * 4; wins = [0] * 4; write_attempts = 0
    began = time.monotonic()
    with torch.no_grad():
        for t in range(args.steps):
            state = env.state()
            before = adapter.capture(env,state)
            noise_scale = collection_noise(before['stage'], cfg['exploration_scale_by_stage'])
            factor=env.noise_factor(state)
            action = agent.bundle.act_frame(before, factor * noise_scale)
            if teacher is not None:
                use_teacher = torch.arange(n,device=env.device) % 16 < 8
                teacher_action = teacher.act(env.observation(state),factor,deterministic=True)[0]
                action[use_teacher] = teacher_action[use_teacher]
                noise_scale[use_teacher] = 0
            original, attempted = guards(env)
            try:
                reward, success, failed, timeout, info = env.advance(action)
            finally:
                unguard(env, original)
            write_attempts += len(attempted)
            row = make_record(adapter, before, env, reward, success, failed, timeout, info)
            row['noise_scale'] = noise_scale
            if teacher is not None:
                row['left_up_force'] = info['state']['left_up_force'].clone()
                row['open_event'] = env.opened.clone()
                row['teacher_action'] = use_teacher
                row['palms'] = info['state']['palms'].clone()
            if not (row['valid'] > 0).all(): raise FloatingPointError('Nonfinite fixed dataset')
            records.append({key: value.cpu() for key, value in row.items()})
            ended = row['boundary'].nonzero().flatten()
            for k in range(4):
                boundaries[k] += int((row['boundary'] & (row['stage'] == k)).sum())
                wins[k] += int((row['success'] & (row['stage'] == k)).sum())
            if len(ended): reset(ended)
            if (t + 1) % 32 == 0: print('COLLECT', t + 1, 'seconds', time.monotonic() - began, flush=True)
    if write_attempts: raise AssertionError('Object writes during native rollouts')
    data = {key: torch.stack([row[key] for row in records]) for key in records[0]}
    manifest = dict(collector_checkpoint=str(args.checkpoint), collector_iteration=saved['iteration'],
        collector_source=str(args.source), collector_source_sha256=saved['manifest']['source_sha256'],
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), seed=args.seed,
        steps=args.steps, worlds=n, transitions=n*args.steps, train_worlds=train_worlds,
        validation='Disjoint worlds; resets exclusively from native held-out fixtures',
        collection='Frozen WM policy; fixed per-skill slots; interleaved calibrated exploration',
        object_write_attempts=write_attempts, boundaries=boundaries, successes=wins,
        reset_counts=reset_counts, bank_sha256=receipt['bank_sha256'], seconds=time.monotonic()-began)
    if teacher is not None:
        manifest.update(collection='Half historical PPO deterministic; half frozen WM policy with interleaved exploration',
                        ppo_collector_sha256=hashlib.sha256(args.ppo_collector.read_bytes()).hexdigest(),
                        ppo_iteration=frozen['iteration'],teacher_fraction=float(data['teacher_action'].float().mean()))
    torch.save(dict(data=data, manifest=manifest, config=cfg, bundle=agent.bundle.state_dict(),
        adapter=dict(active_ids=adapter.ids.cpu(), limits=adapter.limits.cpu(), scale=adapter.scale.cpu()),
        ready=env.ready.cpu(), std=env.initial_std.cpu()), args.output / 'dataset.pt')
    write_json(args.output / 'dataset.json', manifest)
    print('DATASET', json.dumps(manifest), flush=True)


def fit(args):
    import torch
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
    from ar5.tasks.side_move.joint.supermimic.agent import Agent
    from ar5.tasks.side_move.joint.supermimic.replay import Replay
    torch.set_num_threads(4)
    saved = torch.load(args.data, map_location=args.device, weights_only=False)
    params = saved['adapter']; adapter = Adapter(params['active_ids'].tolist(), params['limits'], params['scale'])
    data = saved['data']; steps, worlds = data['stage'].shape
    replay = Replay(steps, worlds, args.device, 1-saved['manifest']['train_worlds']/worlds)
    replay.train_worlds = saved['manifest']['train_worlds']; replay.data = data; replay.steps = steps
    dataset_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    # Counts are part of the report: full private is NOT parameter matched.
    variants = dict(shared_balanced=('shared', [1024]*3, 'balanced'),
                    private_full=('per_stage', [1024]*3, 'balanced'),
                    private_matched=('per_stage', [448]*3, 'balanced'))
    reports = []
    for seed in args.seeds:
        for name, (scope, hidden, sampling) in variants.items():
            if args.shared_only and name != 'shared_balanced': continue
            cfg = dict(saved['config'], seed=seed, wm_scope=scope, wm_sampling=sampling,
                       wm_hidden=hidden, wm_batches=64, wm_max_batches=64, wm_adaptive_batches=False)
            torch.manual_seed(seed)
            agent = Agent(adapter, saved['ready'], saved['std'], cfg, args.device)
            agent.bundle.load_state_dict(saved['bundle'])
            # Only native TRAIN worlds update moments. Actors remain frozen.
            for t in range(steps):
                agent.observe({key: value[t] for key, value in data.items()}, replay.train_worlds, fit_actor_norm=False)
            torch.manual_seed(seed + 100000)  # identical replay draws in equal-budget arms
            began = time.monotonic(); curve = []
            for tick in range(0, args.steps, cfg['wm_batches']):
                result = agent.fit(replay)
                if (tick + cfg['wm_batches']) % 256 == 0 or tick == 0 or tick + cfg['wm_batches'] == args.steps:
                    torch.cuda.synchronize() if args.device.startswith('cuda') else None
                    curve.append(dict(batches=agent.model_updates, seconds=time.monotonic()-began,
                                      by_stage=result['wm_by_stage']))
                    print('FIT', name, seed, agent.model_updates,
                          'position_mm', [round(result['wm_by_stage'][k]['wm_val_position_rollout_rmse']*1000, 2) for k in range(4)],
                          flush=True)
            # Shared-loss gradient cosines expose actual interference on fixed windows.
            interference = None
            if scope == 'shared':
                torch.manual_seed(seed + 200000); vectors = []
                for k in range(4):
                    window = replay.windows(128, cfg['wm_window'], stage=k)
                    loss = agent.model_loss(window, stage=k)[0]
                    grads = torch.autograd.grad(loss, list(agent.model.parameters()))
                    vectors.append(torch.cat([g.detach().flatten() for g in grads]))
                vectors = torch.stack(vectors)
                interference = torch.nn.functional.normalize(vectors, dim=-1) @ torch.nn.functional.normalize(vectors, dim=-1).T
                interference = interference.cpu().tolist()
            report = dict(variant=name, seed=seed, config=cfg, dataset_sha256=dataset_hash,
                parameters=sum(p.numel() for p in agent.model.parameters()),
                parameters_per_member=[sum(p.numel() for p in m.parameters()) for m in agent.model.members],
                batches_total=agent.model_updates, batches_by_stage=agent.model_updates_by_stage,
                model_training_seconds=time.monotonic()-began, learning_curve=curve,
                final_by_stage=result['wm_by_stage'], shared_gradient_cosines=interference,
                policy_updates=agent.policy_updates, policy_changed=any(
                    not torch.equal(value, saved['bundle'][key]) for key, value in agent.bundle.state_dict().items()))
            if report['policy_changed']: raise AssertionError('Offline study modified the common policy')
            torch.save(dict(agent=agent.state_dict(), report=report), args.output / f'{name}-{seed}.pt')
            reports.append(report); write_json(args.output / 'fit-report.json', reports)
            del agent
            if args.device.startswith('cuda'): torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('collect', 'fit'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--ppo-collector',type=Path)
    parser.add_argument('--shared-only',action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261117)
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 29, 43])
    native = len(sys.argv) > 1 and sys.argv[1] == 'collect'
    if native:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    else:
        parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    if not native:
        if args.steps % 64: parser.error('Fit steps must be a multiple of 64 TOTAL gradient batches')
        fit(args); return
    app = AppLauncher(args); status = 0
    try: collect(args)
    except BaseException:
        import traceback
        (args.output / 'error.txt').write_text(traceback.format_exc()); traceback.print_exc(); status = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(status)


if __name__ == '__main__': main()
