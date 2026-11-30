"""Capture unmodified successful Stage2 policy terminal states for Stage3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=1024)
    p.add_argument('--bank-size', type=int, default=8192)
    p.add_argument('--seed', type=int, default=20461110)
    p.add_argument('--output', type=Path, required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(args)
    status = 0
    try:
        collect(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)


def collect(args):
    import torch
    from ar5 import ROOT
    from ar5.tasks.side_move.stage2_probe.env import Stage2Env
    from ar5.tasks.side_move.stage2_probe import logic
    from ar5.tasks.side_move.stage1_probe.ppo import ActorCritic
    torch.set_num_threads(4)
    if args.bank_size <= 0:
        raise ValueError('The terminal-state count must be positive; the trainer enforces at least 8192')
    env = Stage2Env(args.num_envs, args.device, args.seed)
    payload = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
    if payload['manifest']['recipe'] != 's2-v2':
        raise ValueError('Expected the accepted Stage2 s2-v2 policy')
    model = ActorCritic(env.observation_dim, env.ready/env.scale, env.initial_std, False).to(env.device)
    model.load_state_dict(payload['model'])
    model.eval()
    accepted, proofs, batches = [], [], []
    count = attempted = batch_id = 0
    metric_names = ('palm_load', 'bottom_load', 'platform_load', 'body_force', 'arm_table_force',
                    'hand_table_force', 'left_gap', 'right_down', 'com_edge', 'tilt', 'support_x')
    while count < args.bank_size:
        seed = args.seed+batch_id
        obs = env.reset(seed)
        env.physics(450)
        env.set_reference()
        initial = env.state()
        qualified = logic.initial_gate(initial)
        alive = qualified.clone()
        successes = torch.zeros_like(alive)
        failures = torch.zeros_like(alive)
        observation = env.observation(initial)
        with torch.no_grad():
            for step in range(env.max_steps):
                action = model.actor(observation)
                action[~alive] = env.targets[~alive]/env.scale
                observation, _, done, info = env.step(action, auto_reset=False)
                new = alive & info['success']
                ids = new.nonzero().flatten()
                if len(ids):
                    # Test the complete real Stage2 gate, including its history.
                    gate = logic.success_gate(info['state'], env.opened)
                    assert gate[ids].all() and (env.dwell[ids] >= logic.DWELL).all()
                    take = ids[:args.bank_size-count]
                    captured = env.capture(take)
                    accepted.append(captured)
                    proof = dict(source_seed=torch.full((len(take),), seed, dtype=torch.long),
                                 source_lane=take.cpu(), opened=env.opened[take].cpu(),
                                 dwell=env.dwell[take].cpu(), initial_right_z=env.initial_right_z[take].cpu(),
                                 terminal_gate=gate[take].cpu())
                    proof.update({k:info['state'][k][take].detach().cpu() for k in metric_names})
                    proofs.append(proof)
                    count += len(take)
                successes |= new
                failures |= alive & info['failed']
                alive &= ~done
                if not alive.any() or count >= args.bank_size:
                    break
        attempted += env.num_envs
        batches.append(dict(seed=seed, candidates=env.num_envs, qualified_initial=int(qualified.sum()),
                            rejected_initial=int((~qualified).sum()), successes=int(successes.sum()),
                            failures=int(failures.sum()), unscored_alive=int(alive.sum()),
                            stopped_at_bank_target=count>=args.bank_size))
        (args.output/'progress.json').write_text(json.dumps(dict(count=count, required=args.bank_size,
                                                               attempted=attempted, batches=batches), indent=2)+'\n')
        print('HANDOFF BANK', count, '/', args.bank_size, 'seed', seed, 'successes', int(successes.sum()), flush=True)
        env.completed.clear()
        batch_id += 1
        if attempted > args.bank_size*3:
            raise RuntimeError('Stage2 collection acceptance budget exhausted')
    states = {k:torch.cat([a[k] for a in accepted]) for k in accepted[0]}
    proof = {k:torch.cat([a[k] for a in proofs]) for k in proofs[0]}
    source = {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted((ROOT/'ar5/tasks/side_move/stage2_probe').glob('*.py'))}
    source.update({str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in sorted((ROOT/'ar5/tasks/side_move/stage1_probe').glob('*.py'))})
    receipt = dict(stage=3, recipe='s3-v3', origin='unmodified successful Stage2 policy terminals',
                   count=count, attempted=attempted, batches=batches, stage2_recipe='s2-v2',
                   stage2_iteration=payload['iteration'], stage2_checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   all_complete_stage2_terminal_gates=bool(proof['terminal_gate'].all()),
                   minimum_stage2_dwell=int(proof['dwell'].min()), state_transformations=[],
                   stage2_source_sha256=source)
    data = dict(stage=3, recipe='s3-v3', validated=True, states=states, stage2_proof=proof,
                joint_names=env.robot.joint_names, count=count, provenance=receipt)
    tmp = args.output/'stage3-bank.tmp'
    torch.save(data, tmp)
    tmp.replace(args.output/'stage3-bank.pt')
    receipt['bank_sha256'] = hashlib.sha256((args.output/'stage3-bank.pt').read_bytes()).hexdigest()
    (args.output/'bank.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('COMPLETE', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
