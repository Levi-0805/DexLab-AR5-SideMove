"""Fresh-process, same-environment-ID native tests of model action-bias directions.

Each condition starts a fresh simulator with the same seed, native fixtures,
world IDs and common policy/critic. Summarize rejects mismatched initial states.
Use +/- model directions, random directions and two independent zero controls.
This avoids the cross-world contact-cache divergence diagnosed by the clone probe.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def run(args):
    import torch
    from ar5.tasks.side_move.joint.runner import load_banks, atomic_json
    from ar5.tasks.side_move.joint.bank import ResetBank
    from ar5.tasks.side_move.joint.env import JointEnv
    from ar5.tasks.side_move.joint.bootstrap import guards, unguard
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
    from ar5.tasks.side_move.joint.supermimic.agent import Agent
    from ar5.tasks.side_move.joint.supermimic.runner import make_record
    from ar5.tasks.side_move.joint.supermimic.networks import fixed_parameters
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    saved = torch.load(args.model, map_location=args.device, weights_only=False)
    cfg = dict(saved['report']['config'], amp=False)
    payload, receipt = load_banks(cfg['bank_path'])
    bank = ResetBank(payload['seeds'], payload['groups'], seed=args.seed)
    env = JointEnv(args.num_envs, args.device, args.seed, bank, payload['holding_ready'])
    adapter = Adapter(env.base.ids, env.base.limits, env.scale)
    agent = Agent(adapter, env.ready, env.initial_std, cfg, env.device)
    agent.load_state_dict(saved['agent'])
    coefficients=None
    if args.open_calibration:
        from open_insert_reward import reconstruct
        coefficients=torch.load(args.open_calibration,map_location=env.device,weights_only=False)['coefficients']
    n = env.num_envs; per_stage = n // 4
    if n % 4: raise ValueError('Need equally sized per-stage groups')
    generator = torch.Generator().manual_seed(args.seed + 1)
    states, labels = [], []
    for k in range(4):
        families = payload['holdout_groups'][k]; present = families.unique(); indices = []
        for j, family in enumerate(present):
            eligible = (families == family).nonzero().flatten()
            count = per_stage // len(present) + (j < per_stage % len(present))
            if count > len(eligible): raise ValueError('Not enough unique held-out fixtures')
            indices.append(eligible[torch.randperm(len(eligible), generator=generator)[:count]])
        states.append(payload['holdout'][k, torch.cat(indices)])
        labels.append(torch.full((per_stage,), k, dtype=torch.long))
    labels = torch.cat(labels).to(env.device); ids = torch.arange(n, device=env.device)
    env.restore(torch.cat(states), ids, labels)
    prefix_policy=None
    if args.ppo_prefix:
        from ar5.tasks.side_move.joint.ppo import IndependentBundle
        frozen=torch.load(args.ppo_prefix,map_location=env.device,weights_only=False)
        if frozen['manifest']['bank_sha256']!=receipt['bank_sha256']: raise ValueError('Prefix bank mismatch')
        prefix_policy=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std).to(env.device)
        prefix_policy.load_state_dict(frozen['model'])
    original, attempted = guards(env)
    warm_boundary = torch.zeros(n, dtype=torch.bool, device=env.device)
    try:
        with torch.no_grad():
            for _ in range(args.warmup):
                frame = adapter.capture(env)
                action = agent.bundle.act_frame(frame, torch.ones(n, device=env.device), deterministic=True)
                if prefix_policy is not None:
                    prefix=(ids%2==1)&(labels==1)
                    teacher_action=prefix_policy.act(env.observation(),torch.ones(n,device=env.device),True)[0]
                    action[prefix]=teacher_action[prefix]
                _, success, failed, timeout, _ = env.advance(action)
                warm_boundary |= success | failed | timeout
        initial = adapter.capture(env)
        gd = torch.zeros(n, 26, device=env.device); gr = torch.zeros_like(gd); gv = torch.zeros_like(gd)
        direction = torch.zeros_like(gd); bootstrap_scale = [None] * 4
        if args.direction == 'model':
            for k, policy in enumerate(agent.bundle.policies):
                ix = (labels == k).nonzero().flatten()
                frame = {key: value[ix].clone() for key, value in initial.items()}
                bias = torch.zeros(len(ix), 26, device=env.device, requires_grad=True)
                dense = torch.zeros(len(ix), device=env.device); objective = torch.zeros_like(dense)
                alive = torch.ones_like(dense); discount = 1.
                # Native dense terms contain in-place accumulations. Preserve saved
                # tensors for autograd when that exact reward is used in BPTT.
                from contextlib import nullcontext
                analytic=k==1 and coefficients is not None
                safe_backward=torch.autograd.graph.allow_mutation_on_saved_tensors() if analytic else nullcontext()
                with fixed_parameters(agent.model.for_stage(k), policy), safe_backward:
                    for _ in range(cfg['imagination_horizon']):
                        action = policy(adapter.observation(frame, k)) + bias * policy.std
                        cost = adapter.command(action, frame['stage'])[1]
                        prev_open=frame['aux'][:,4]
                        frame, reward, done, heads = agent.model.for_stage(k)(frame, action)
                        step_dense=(.1*heads[:,0]).clamp(-.1,.2)-cost
                        if analytic:
                            geometric,opened,_=reconstruct(frame,adapter,env.base.arms,coefficients,prev_open,action)
                            reward=reward+geometric-step_dense
                            step_dense=geometric
                            frame=dict(frame,aux=torch.cat((frame['aux'][:,:4],opened[:,None],frame['aux'][:,5:]),-1))
                        dense = dense + discount * step_dense
                        objective = objective + discount * alive * reward
                        alive = alive*(1-done); discount *= cfg['gamma']
                    bootstrap = discount*alive*policy.value(adapter.critic_input(frame, k), target=True)
                    gd[ix] = torch.autograd.grad(dense.sum(), bias, retain_graph=True)[0].detach()
                    gr[ix] = torch.autograd.grad(objective.sum(), bias, retain_graph=True)[0].detach()
                    gv[ix] = torch.autograd.grad(bootstrap.sum(), bias)[0].detach()
                # Same reward/bootstrap norm-budget principle as the learner,
                # measured in local bias coordinates rather than Actor weights.
                scale = (cfg['max_bootstrap_grad_ratio']*gr[ix].norm().clamp_min(cfg['bootstrap_grad_floor']) /
                         gv[ix].norm().clamp_min(1e-12)).clamp_max(1.)
                bootstrap_scale[k] = float(scale)
                direction[ix] = gd[ix] if args.dense_only else gr[ix] + scale*gv[ix]
        elif args.direction == 'random':
            g = torch.Generator(device=env.device).manual_seed(args.seed + 200 + args.random_index)
            direction = torch.randn(n, 26, device=env.device, generator=g)
        direction = direction / direction.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
        if not torch.isfinite(direction).all(): raise FloatingPointError('Invalid BPTT direction')
        std = torch.stack([p.std for p in agent.bundle.policies])[labels]
        delta = args.sign * args.radius * direction * std
        alive = ~warm_boundary; boundary = warm_boundary.clone()
        dense_native = torch.zeros(n, device=env.device); reward_native = torch.zeros_like(dense_native)
        support_steps=torch.zeros_like(dense_native);opened_native=initial['aux'][:,4].bool().clone()
        discount = 1.
        with torch.no_grad():
            for _ in range(cfg['imagination_horizon']):
                before = adapter.capture(env)
                action = agent.bundle.act_frame(before, torch.ones_like(dense_native), deterministic=True) + delta
                action[~alive] = env.base.targets[~alive] / env.scale[env.stage[~alive]]
                reward, success, failed, timeout, info = env.advance(action)
                record = make_record(adapter, before, env, reward, success, failed, timeout, info)
                s=info['state']
                bilateral=(s['bottom_load'] > s['weight'][:,None]*s['pos'].new_tensor([.07,.10])).all(-1)
                support_steps+=(alive & bilateral & env.opened).float()
                opened_native|=alive & env.opened
                cost = adapter.command(action, before['stage'])[1]
                dense_native += discount * alive * (.1*record['dense']-cost)
                reward_native += discount * alive * reward
                boundary |= record['boundary']; alive &= ~record['boundary']; discount *= cfg['gamma']
            final = adapter.capture(env); values = torch.zeros_like(reward_native)
            for k, policy in enumerate(agent.bundle.policies):
                mask = final['stage'] == k; sub = {key: value[mask] for key, value in final.items()}
                values[mask] = policy.value(adapter.critic_input(sub, k), target=True)
            full_native = reward_native + discount * alive * values
    finally:
        unguard(env, original)
    if attempted: raise AssertionError('Native rollout modified an object state')
    manifest = dict(direction=args.direction, sign=args.sign, radius_rms_std=args.radius,
        random_index=args.random_index, seed=args.seed, worlds=n, warmup=args.warmup,
        horizon=cfg['imagination_horizon'], model=str(args.model), variant=saved['report']['variant'],
        fit_seed=saved['report']['seed'], dataset_sha256=saved['report']['dataset_sha256'],
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), bank_sha256=receipt['bank_sha256'],
        neural_inference='Common FP32 Actor/Critic/model', object_write_attempts=len(attempted),
        direction_definition=('dense objective in local action-bias coordinates' if args.dense_only else
                              'BPTT reward gradient + norm-budgeted bootstrap gradient in per-state action-bias coordinates'),
        open_reward='geometry and predicted contact' if coefficients is not None else 'learned scalar',
        ppo_prefix_sha256=hashlib.sha256(args.ppo_prefix.read_bytes()).hexdigest() if args.ppo_prefix else None,
        force_readout_sha256=hashlib.sha256(args.open_calibration.read_bytes()).hexdigest() if args.open_calibration else None,
        bootstrap_gradient_scale=bootstrap_scale)
    torch.save(dict(initial={key: value.cpu() for key, value in initial.items()}, labels=labels.cpu(),
        bundle={key: value.cpu() for key, value in agent.bundle.state_dict().items()},
        dense=dense_native.cpu(), reward=reward_native.cpu(), full=full_native.cpu(),
        boundary=boundary.cpu(),warm_boundary=warm_boundary.cpu(),support_steps=support_steps.cpu(),opened=opened_native.cpu(), direction=direction.cpu(), dense_gradient=gd.cpu(),
        reward_gradient=gr.cpu(), bootstrap_gradient=gv.cpu(), manifest=manifest), args.output/'raw.pt')
    atomic_json(args.output/'manifest.json', manifest)
    print('FRESH DIRECTION', args.output.name,
          [round(float(dense_native[labels == k].mean()), 6) for k in range(4)], flush=True)


def summarize(args):
    import torch
    paths = sorted(args.output.glob('*/raw.pt'))
    records = {path.parent.name: torch.load(path, map_location='cpu', weights_only=False) for path in paths}
    base, duplicate = records['zero0'], records['zero1']
    controls = {}; results = []

    def stats(values):
        if not len(values): return dict(n=0, mean=None, ci95=None)
        g = torch.Generator().manual_seed(20261119)
        means = values[torch.randint(len(values), (2000, len(values)), generator=g)].mean(-1)
        return dict(n=len(values), mean=float(values.mean()), positive_fraction=float((values > 0).float().mean()),
                    ci95=[float(torch.quantile(means, q)) for q in (.025, .975)])

    def valid_pair(value):
        errors = {key: (value['initial'][key]-base['initial'][key]).abs().reshape(len(base['labels']), -1).amax(-1)
                  for key in ('s', 'aux', 'c', 'ref')}
        physical = (value['initial']['s'][:, :107]-base['initial']['s'][:, :107]).abs().amax(-1)
        # Tight checks include contact data, references and process clocks.
        matched = physical < 5e-5
        for error in errors.values(): matched &= error < 5e-4
        if any(not torch.equal(v, base['bundle'][key]) for key, v in value['bundle'].items()):
            raise ValueError('Condition changed the common policy/critic')
        return matched & ~value['boundary'] & ~base['boundary'], {key: float(error.max()) for key, error in errors.items()}

    control_valid, control_errors = valid_pair(duplicate)
    for k in range(4):
        mask = (base['labels'] == k) & control_valid
        controls[k] = dict(matched=int(mask.sum()), candidates=int((base['labels'] == k).sum()),
                           dense_absolute_difference=stats((duplicate['dense']-base['dense'])[mask].abs()),
                           full_absolute_difference=stats((duplicate['full']-base['full'])[mask].abs()))
    for name, plus in records.items():
        if not name.endswith('-plus'): continue
        minus = records[name[:-5]+'-minus']
        vp, ep = valid_pair(plus); vm, em = valid_pair(minus)
        rows = {}
        for k in range(4):
            mask = (base['labels'] == k) & control_valid & vp & vm
            rows[k] = dict(matched=int(mask.sum()), candidates=int((base['labels'] == k).sum()),
                dense_plus_change=stats((plus['dense']-base['dense'])[mask]),
                dense_minus_change=stats((minus['dense']-base['dense'])[mask]),
                dense_plus_minus=stats((plus['dense']-minus['dense'])[mask]),
                full_plus_change=stats((plus['full']-base['full'])[mask]),
                full_plus_minus=stats((plus['full']-minus['full'])[mask]))
        if 'support_steps' in plus:
            # Include terminal trials; the cumulative return already stops at their boundary.
            same=all(v<5e-4 for v in (*ep.values(),*em.values(),*control_errors.values()))
            if not same: raise ValueError('Cannot compare all-start contact outcomes with mismatched starts')
            mask=(base['labels']==1) & ~base['warm_boundary']
            rows[1]['all_starts']=dict(dense_plus_change=stats((plus['dense']-base['dense'])[mask]),
                dense_plus_minus=stats((plus['dense']-minus['dense'])[mask]),
                support_step_change=stats((plus['support_steps']-base['support_steps'])[mask]),
                open_rate_change=stats((plus['opened'].float()-base['opened'].float())[mask]))
        results.append(dict(name=name[:-5], condition=plus['manifest'],
                            initial_max_errors_plus=ep, initial_max_errors_minus=em, stages=rows))
    report = dict(protocol='Fresh independent simulator for each +/- direction; same seed, native fixtures and world IDs',
        limitation='Local per-state action-bias diagnostic, not exact Actor Adam steps or convergence. CI resamples held-out starts.',
        controls=controls, duplicate_initial_max_errors=control_errors, conditions=results)
    if {'analytic-plus','analytic-minus','learned-plus','random-plus'} <= records.keys():
        required=('zero1','analytic-plus','analytic-minus','learned-plus','random-plus')
        if any(not torch.equal(records[key]['warm_boundary'],base['warm_boundary']) for key in required):
            raise ValueError('Probe conditions differ before treatment')
        stage=(base['labels']==1)&~base['warm_boundary']
        plus=records['analytic-plus']
        zero_exact=all(torch.equal(duplicate[key][stage],base[key][stage]) for key in ('dense','reward','support_steps','opened'))
        estimates={name:stats((plus['dense']-records[other]['dense'])[stage]) for name,other in
                   [('vs_zero','zero0'),('vs_minus','analytic-minus'),('vs_random','random-plus'),('vs_learned','learned-plus')]}
        support=stats((plus['support_steps']-base['support_steps'])[stage])
        passed=bool(stage.any()) and zero_exact and all(estimates[key]['ci95'][0]>0
                   for key in ('vs_zero','vs_minus','vs_random')) and support['mean']>0
        report['open_insert_screen']=dict(eligible=int(stage.sum()),zero_reproduced=zero_exact,
                native_dense=estimates,supported_open_steps=support,passed=passed,
                decision='Eligible for a controlled auxiliary policy pilot' if passed else 'Keep native PPO for policy optimization')
    temporary=args.output/'fresh-direction-report.tmp'; temporary.write_text(json.dumps(report,indent=2)+'\n')
    temporary.replace(args.output/'fresh-direction-report.json')
    print(json.dumps(dict(control_matched={k:v['matched'] for k,v in controls.items()}, conditions=len(results))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'summarize'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--direction', choices=('zero','random','model'), default='model')
    parser.add_argument('--ppo-prefix',type=Path)
    parser.add_argument('--open-calibration',type=Path)
    parser.add_argument('--dense-only',action='store_true')
    parser.add_argument('--sign', type=int, choices=(-1,1), default=1)
    parser.add_argument('--random-index', type=int, default=0)
    parser.add_argument('--radius', type=float, default=.15)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261118)
    native = len(sys.argv)>1 and sys.argv[1]=='run'
    if native:
        from isaaclab.app import AppLauncher
        AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args();sys.path.insert(0,str(args.source));args.output.mkdir(parents=True,exist_ok=True)
    if not native: summarize(args);return
    app=AppLauncher(args);status=0
    try:run(args)
    except BaseException:
        import traceback
        (args.output/'error.txt').write_text(traceback.format_exc());traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


if __name__=='__main__':main()
