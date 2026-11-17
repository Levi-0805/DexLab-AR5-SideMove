"""One fresh simulator per frozen policy and validation kind, with initial hashes.

Only the compact policy bundle is loaded. No world model, optimizer, reset bank
updates or Actor training run in this validation. Compare equal world IDs and
record the physical/task inputs before the first action to audit paired starts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def validate(args):
    import torch
    from ar5.tasks.side_move.joint.runner import load_banks, atomic_json
    from ar5.tasks.side_move.joint.bank import ResetBank
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.evaluation import evaluate
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter, POLICY_DIMS
    from ar5.tasks.side_move.joint.supermimic.networks import Bundle
    from ar5.tasks.side_move.joint.supermimic.runner import EvaluationBundle
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    manifest = saved['manifest']; cfg = manifest['config']
    if manifest['algorithm'] != 'supermimic_native_value_bptt_v4': raise ValueError('Expected a V4 checkpoint')
    if tuple(manifest['policy_input_dimensions']) != POLICY_DIMS: raise ValueError('Actor schema differs')
    runtime_hashes={name:hashlib.sha256((args.source/name).read_bytes()).hexdigest() for name in manifest['source_sha256']}
    if runtime_hashes != manifest['source_sha256']: raise ValueError('Runtime source differs from checkpoint')
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    payload, receipt = load_banks(cfg['bank_path'])
    if receipt['bank_sha256'] != manifest['bank_sha256']: raise ValueError('Reset bank changed')
    bank = ResetBank(payload['seeds'], payload['groups'], seed=cfg['seed'])
    env = JointEnv(args.num_envs, args.device, cfg['seed'], bank, payload['holding_ready'])
    adapter = Adapter(env.base.ids, env.base.limits, env.scale)
    bundle = Bundle(adapter, env.ready, env.initial_std, cfg['seed'], cfg['amp']).to(env.device)
    bundle.load_state_dict(saved['agent']['bundle'])
    agent = SimpleNamespace(adapter=adapter, bundle=bundle, cfg=cfg)

    class RecordedBundle(EvaluationBundle):
        initial = None
        def act(self, obs, factor, deterministic=False):
            if self.initial is None:
                self.initial = {key:value.cpu() for key,value in adapter.capture(env).items()}
            return super().act(obs, factor, deterministic)

    wrapped = RecordedBundle(agent, env)
    chain = args.kind == 'chain'
    report, _ = evaluate(env, wrapped, payload, cfg['seed']+(200000 if chain else 100000), chain=chain)
    report.update(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        iteration=saved['iteration'], training_samples=saved['samples'], source_sha256=manifest['source_sha256'],
        model_scope=manifest['world_model_scope'], bank_sha256=receipt['bank_sha256'],
        simulator_worlds=env.num_envs, policy_dimensions=POLICY_DIMS,
        world_model_loaded=False, optimizer_loaded=False, updated_weights=False,
        runtime_source_matches_checkpoint=True,
        context='Fresh simulator process for this policy and validation kind; same seed, world IDs and fixtures',
        initial_input_sha256={key:hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest() for key,value in wrapped.initial.items()})
    torch.save(wrapped.initial, args.output/'initial-inputs.pt')
    atomic_json(args.output/'validation.json', report)
    print('FRESH VALIDATION', args.kind, manifest['world_model_scope'], saved['iteration'],
          report['successes'], '/', report['candidates'],
          {k:[v['successes'],v['candidates']] for k,v in report.get('stages',{}).items()}, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--kind',choices=('skills','chain'),required=True)
    parser.add_argument('--num-envs',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args();sys.path.insert(0,str(args.source));args.output.mkdir(parents=True,exist_ok=True)
    app=AppLauncher(args);status=0
    try:validate(args)
    except BaseException:
        import traceback
        (args.output/'error.txt').write_text(traceback.format_exc());traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


if __name__=='__main__':main()
