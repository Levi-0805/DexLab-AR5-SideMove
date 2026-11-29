"""Capture three pre-success snapshots per qualified trajectory from the training split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def collect(args):
    import torch
    from ar5.tasks.side_move.joint.curriculum import FAMILIES, history
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.ppo import IndependentBundle
    from ar5.tasks.side_move.joint.runner import atomic_json, load_banks, save
    from ar5.tasks.side_move.joint.state import STATE_DIM, capture
    from ar5.tasks.side_move.stage1_probe.logic import progress_pose
    started = time.monotonic()
    torch.set_num_threads(4)
    payload, receipt = load_banks(args.bank)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if saved['manifest']['bank_sha256'] != receipt['bank_sha256']:
        raise ValueError('Historical policy used a different bank')
    env = JointEnv(args.num_envs, args.device, args.seed, holding_ready=payload['holding_ready'])
    policy = IndependentBundle(env.observation_dim, env.ready, env.scale, env.initial_std).to(env.device)
    policy.load_state_dict(saved['model'])
    generator = torch.Generator().manual_seed(args.seed)
    pool = payload['seeds'][0]
    if args.num_envs > len(pool):
        raise ValueError('Need unique training starts')
    starts = torch.randperm(len(pool), generator=generator)[:args.num_envs]
    ids = torch.arange(args.num_envs, device=env.device)
    env.restore(pool[starts], ids, torch.zeros_like(ids))
    seen = torch.zeros(3, args.num_envs, dtype=torch.bool, device=env.device)
    saved_states = torch.zeros(3, args.num_envs, STATE_DIM)
    saved_history = torch.zeros(3, args.num_envs, 12)
    active, won = torch.ones_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)
    with torch.no_grad():
        for t in range(600):
            s = env.state()
            action = policy.act(env.observation(s), env.noise_factor(s), deterministic=True)[0]
            action[~active] = env.base.targets[~active] / env.scale[0]
            _, success, failed, timeout, info = env.advance(action)
            won |= active & success & ~failed
            active &= ~(success | failed | timeout)
            s = info['state']
            progress = progress_pose(s)[0]
            masks = (s['left_push'] > .4, env.base.had_push & (progress >= .55),
                     env.base.had_push & (s['bottom_load'][:, 1] > .10*s['weight']) & (progress >= .75))
            for k, mask in enumerate(masks):
                rows = ids[mask & active & ~seen[k]]
                if len(rows):
                    saved_states[k, rows.cpu()] = capture(env.base, rows)
                    saved_history[k, rows.cpu()] = history(env, rows)
                    seen[k, rows] = True
            if not active.any():
                break
    keep = (seen & won[None]).cpu()
    family, scene = keep.nonzero(as_tuple=True)
    counts = keep.sum(1).tolist()
    if min(counts) < 32:
        raise RuntimeError(f'Insufficient successful training trajectories per family {counts}')
    provenance = dict(parent_bank_sha256=receipt['bank_sha256'], source_split='train',
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      policy_iteration=saved['iteration'], seed=args.seed, families=FAMILIES,
                      counts=counts, successes=int(won.sum()), starts=len(ids), seconds=time.monotonic()-started)
    save(args.output, dict(**provenance, states=saved_states[keep], history=saved_history[keep],
                           family=family, training_start_indices=starts[scene]))
    atomic_json(args.output.with_suffix('.json'), dict(**provenance, sha256=hashlib.sha256(args.output.read_bytes()).hexdigest()))


if __name__ == '__main__':
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-envs', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=20261118)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args)
    try:
        collect(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
