"""Evaluate a frozen PPO snapshot against native skill and full-chain starts."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def validate(args):
    import torch
    from ar5 import ROOT
    from ar5.tasks.side_move.joint.runner import atomic_json, load_banks, configure_ppo_observations
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.bank import ResetBank
    from ar5.tasks.side_move.joint.ppo import IndependentBundle
    from ar5.tasks.side_move.joint.evaluation import evaluate
    torch.set_num_threads(4)
    snap = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    manifest = snap['manifest']
    cfg = manifest['config']
    for name, expected in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Evaluation code differs from learner in {name}')
    payload, receipt = load_banks(ROOT/cfg['bank_path'])
    if receipt['bank_sha256'] != manifest['bank_sha256']:
        raise ValueError('Evaluation bank differs from learner')
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    bank = ResetBank(payload['seeds'],payload['groups'],seed=cfg['seed'])
    env = JointEnv(args.num_envs, args.device, cfg['seed'], bank, payload['holding_ready'])
    env.reset(cfg['seed'])
    compact = cfg.get('compact_actor',False)
    configure_ppo_observations(env, compact)
    bundle = IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed'],compact).to(env.device)
    bundle.load_state_dict(snap['model'])
    chain = args.kind == 'chain'
    result,_ = evaluate(env,bundle,payload,cfg['seed']+(200000 if chain else 100000),chain,stochastic=args.kind=='noisy')
    result.update(iteration=snap['iteration'],samples=snap['samples'],learner_elapsed=snap.get('elapsed', 0.),
                  bank_sha256=receipt['bank_sha256'],gpu=torch.cuda.get_device_name(),
                  snapshot_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest())
    atomic_json(args.output,result)


if __name__ == '__main__':
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--kind',choices=('skills','noisy','chain'),required=True)
    p.add_argument('--num-envs',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    app=AppLauncher(args)
    try:
        validate(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
