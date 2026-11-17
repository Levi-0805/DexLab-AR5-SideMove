"""Audit frozen checkpoints against native Monte Carlo returns and model rollouts.

Use --source to audit the preserved implementation which wrote a checkpoint.
No optimizer, reset reservoir or checkpoint is modified. Output is diagnostic.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--noise-scale', type=float, nargs='+', default=[0.])
    parser.add_argument('--num-envs', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    app = AppLauncher(args)
    status = 0
    try:
        import torch
        from ar5.tasks.side_move.joint.runner import load_banks
        from ar5.tasks.side_move.joint.bank import ResetBank
        from ar5.tasks.side_move.joint.env import JointEnv
        from ar5.tasks.side_move.joint.bootstrap import guards, unguard
        from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
        from ar5.tasks.side_move.joint.supermimic.agent import Agent
        torch.set_num_threads(4)
        first = torch.load(args.checkpoint[0], map_location=args.device, weights_only=False)
        cfg = first['manifest']['config']; torch.manual_seed(cfg['seed'])
        payload, _ = load_banks(cfg['bank_path'])
        bank = ResetBank(payload['seeds'], payload['groups'], seed=cfg['seed'])
        env = JointEnv(args.num_envs, args.device, cfg['seed'], bank, payload['holding_ready'])
        adapter = Adapter(env.base.ids, env.base.limits, env.scale)
        agent = Agent(adapter, env.ready, env.initial_std, cfg, env.device)
        n = args.num_envs; per_stage = n // 4
        generator = torch.Generator().manual_seed(cfg['seed'] + 100000)
        states = []; stages = []
        for k in range(4):
            choices = []
            groups = payload['holdout_groups'][k]
            present = groups.unique()
            for j, group in enumerate(present):
                ix = (groups == group).nonzero().flatten()
                count = per_stage // len(present) + (j < per_stage % len(present))
                choices.append(ix[torch.randperm(len(ix), generator=generator)[:count]])
            ix = torch.cat(choices)
            states.append(payload['holdout'][k, ix]); stages.append(torch.full((len(ix),), k))
        states = torch.cat(states); stages = torch.cat(stages).to(env.device)
        ids = torch.arange(n, device=env.device)

        def numbers(value, mask):
            v = value[mask].float()
            return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                        p95=float(torch.quantile(v, .95)))

        def values(frame):
            result = frame['s'].new_empty(n)
            for k, policy in enumerate(agent.bundle.policies):
                mask = frame['stage'] == k
                sub = {key: value[mask] for key, value in frame.items()}
                result[mask] = policy.value(adapter.critic_input(sub, k))
            return result

        reports = []
        with torch.no_grad():
            for checkpoint in args.checkpoint:
                saved = torch.load(checkpoint, map_location=env.device, weights_only=False)
                agent.load_state_dict(saved['agent'])
                for noise_scale in args.noise_scale:
                    torch.manual_seed(cfg['seed'] + 100007)
                    env.restore(states, ids, stages)
                    initial = adapter.capture(env)
                    native_v0 = values(initial)
                    imagined = initial
                    survival = torch.ones(n, device=env.device)
                    imagined_return = torch.zeros_like(survival); discount = 1.
                    for t in range(cfg['imagination_horizon']):
                        action = agent.bundle.act_frame(imagined, torch.ones_like(survival), deterministic=True)
                        imagined, reward, done, _ = agent.model(imagined, action)
                        imagined_return += discount * survival * reward
                        survival *= 1 - done; discount *= cfg['gamma']
                    imag_vh = values(imagined)
                    bootstrap = discount * survival * imag_vh
                    native_return = torch.zeros(n, device=env.device)
                    alive = torch.ones(n, dtype=torch.bool, device=env.device)
                    wins = torch.zeros_like(alive); real_vh = None; physical_error = None
                    original, attempted = guards(env)
                    try:
                        for t in range(int(env.max_steps.max())):
                            frame = adapter.capture(env)
                            action = agent.bundle.act_frame(frame, env.noise_factor() * noise_scale,
                                                           deterministic=noise_scale == 0)
                            action[~alive] = env.base.targets[~alive] / env.scale[env.stage[~alive]]
                            reward, success, failed, timeout, info = env.advance(action)
                            native_return += cfg['gamma'] ** t * alive * reward
                            wins |= alive & success & ~failed
                            alive &= ~(success | failed | timeout)
                            if t + 1 == cfg['imagination_horizon']:
                                real = adapter.capture(env)
                                real_vh = values(real)
                                physical_error = (real['s'][:, 92:95] - imagined['s'][:, 92:95]).norm(dim=-1)
                            if not alive.any(): break
                    finally:
                        unguard(env, original)
                    rows = {}
                    for k in range(4):
                        mask = stages == k
                        rows[k] = dict(successes=int(wins[mask].sum()), candidates=int(mask.sum()),
                            native_return=numbers(native_return, mask), native_v0=numbers(native_v0, mask),
                            native_vh=numbers(real_vh, mask) if real_vh is not None else None,
                            imagined_vh=numbers(imag_vh, mask),
                            imagined_reward_return=numbers(imagined_return, mask),
                            imagined_bootstrap=numbers(bootstrap, mask),
                            imagined_objective=numbers(imagined_return + bootstrap, mask),
                            value_overestimate=numbers(native_v0 - native_return, mask),
                            position_error_at_horizon=numbers(physical_error, mask) if physical_error is not None else None)
                    report = dict(checkpoint=str(checkpoint), iteration=saved['iteration'], noise_scale=noise_scale,
                                  object_write_attempts=len(attempted), stages=rows)
                    reports.append(report)
                    (args.output / 'audit.json').write_text(json.dumps(reports, indent=2) + '\n')
                    print('AUDIT', saved['iteration'], noise_scale,
                          {k:dict(success=r['successes'], value=r['native_v0']['mean'],
                                  real_return=r['native_return']['mean'], imagined_end_value=r['imagined_vh']['mean'])
                           for k, r in rows.items()}, flush=True)
    except BaseException:
        import traceback
        (args.output / 'error.txt').write_text(traceback.format_exc()); traceback.print_exc(); status = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(status)


if __name__ == '__main__': main()
