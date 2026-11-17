"""Native finite differences and paired BPTT-direction tests on common states.

This is an action-bias diagnostic, not a policy-learning benchmark. Every clone
is restored once, then warmed together; no sequential contact-cache restoration.
Two FD radii, duplicate zero-bias controls, and random directions expose numerical
noise and discontinuities. Actor/critic are identical in every model condition.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--models', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--states-per-stage', type=int, default=8)
    parser.add_argument('--fd-radius', type=float, nargs=2, default=[.25, .125])
    parser.add_argument('--direction-radius', type=float, default=.15)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261118)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source)); app = AppLauncher(args)
    status = 0
    try: run(args)
    except BaseException:
        import traceback
        (args.output / 'error.txt').write_text(traceback.format_exc()); traceback.print_exc(); status = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush(); os._exit(status)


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
    first = torch.load(args.models[0], map_location=args.device, weights_only=False)
    cfg = first['report']['config']; payload, receipt = load_banks(cfg['bank_path'])
    per_stage = args.states_per_stage; base_count = per_stage * 4
    groups = 2 + 2*26*len(args.fd_radius) + 2*len(args.models) + 4
    n = base_count * groups
    if n > 4096: raise ValueError('Reduce states or model variants to fit <=4096 physical clones')
    bank = ResetBank(payload['seeds'], payload['groups'], seed=args.seed)
    env = JointEnv(n, args.device, args.seed, bank, payload['holding_ready'])
    adapter = Adapter(env.base.ids, env.base.limits, env.scale)
    agent = Agent(adapter, env.ready, env.initial_std, cfg, env.device)
    agent.load_state_dict(first['agent']); common_bundle = first['agent']['bundle']
    # All native controls and learned predictions use FP32 inference here.
    for policy in agent.bundle.policies: policy.amp = False
    generator = torch.Generator().manual_seed(args.seed + 1)
    states, labels = [], []
    for k in range(4):
        families = payload['holdout_groups'][k]; present = families.unique(); indices = []
        for j, family in enumerate(present):
            eligible = (families == family).nonzero().flatten()
            count = per_stage // len(present) + (j < per_stage % len(present))
            indices.append(eligible[torch.randperm(len(eligible), generator=generator)[:count]])
        states.append(payload['holdout'][k, torch.cat(indices)])
        labels.append(torch.full((per_stage,), k, dtype=torch.long))
    states = torch.cat(states); labels = torch.cat(labels).to(env.device)
    ids = torch.arange(n, device=env.device)
    env.restore(states.repeat_interleave(groups, 0), ids, labels.repeat_interleave(groups))
    original, attempted = guards(env)
    warm_boundary = torch.zeros(n, dtype=torch.bool, device=env.device)
    try:
        with torch.no_grad():
            for _ in range(args.warmup):
                frame = adapter.capture(env)
                action = agent.bundle.act_frame(frame, torch.ones(n, device=env.device), deterministic=True)
                _, success, failed, timeout, _ = env.advance(action)
                warm_boundary |= success | failed | timeout
        initial = adapter.capture(env)
        base = {key: value[::groups].clone() for key, value in initial.items()}
        position_spread = (initial['s'][:, 92:95].reshape(base_count, groups, 3) - base['s'][:, None, 92:95]).norm(dim=-1)
        joint_spread = (initial['s'][:, :46].reshape(base_count, groups, 46) - base['s'][:, None, :46]).square().mean(-1).sqrt()
        context_spread = (initial['c'].reshape(base_count, groups, -1) - base['c'][:, None]).abs().amax(-1)
        predictions = []; names = []; dense_grads = []; full_grads = []
        offsets = torch.zeros(base_count, groups, 26, device=env.device)
        for e, radius in enumerate(args.fd_radius):
            for joint in range(26):
                col = 2 + e*52 + joint*2
                offsets[:, col, joint] = radius; offsets[:, col+1, joint] = -radius
        direction_start = 2 + 52*len(args.fd_radius)
        for m, checkpoint in enumerate(args.models):
            saved = torch.load(checkpoint, map_location=env.device, weights_only=False)
            if saved['report']['dataset_sha256'] != first['report']['dataset_sha256']:
                raise ValueError('Models were fitted to different native datasets')
            if any(not torch.equal(v, common_bundle[k]) for k, v in saved['agent']['bundle'].items()):
                raise ValueError('Actors or critics differ across diagnostic conditions')
            model_cfg = dict(saved['report']['config'], amp=False)
            model_agent = Agent(adapter, env.ready, env.initial_std, model_cfg, env.device)
            model_agent.load_state_dict(saved['agent'])
            gd = torch.zeros(base_count, 26, device=env.device); gf = torch.zeros_like(gd)
            estimated = torch.zeros(base_count, 3, device=env.device)
            for k, policy in enumerate(model_agent.bundle.policies):
                ix = (labels == k).nonzero().flatten()
                frame = {key: value[ix] for key, value in base.items()}
                bias = torch.zeros(len(ix), 26, device=env.device, requires_grad=True)
                dense = torch.zeros(len(ix), device=env.device); reward_return = torch.zeros_like(dense)
                survival = torch.ones_like(dense); discount = 1.
                model = model_agent.model.for_stage(k)
                with fixed_parameters(model, policy):
                    for _ in range(cfg['imagination_horizon']):
                        action = policy(adapter.observation(frame, k)) + bias * policy.std
                        cost = adapter.command(action, frame['stage'])[1]
                        frame, reward, done, heads = model(frame, action)
                        dense = dense + discount * ((.1*heads[:, 0]).clamp(-.1, .2) - cost)
                        reward_return = reward_return + discount * survival * reward
                        survival = survival * (1-done); discount *= cfg['gamma']
                    value = discount * survival * policy.value(adapter.critic_input(frame, k), target=True)
                    full = reward_return + value
                    gd[ix] = torch.autograd.grad(dense.sum(), bias, retain_graph=True)[0].detach()
                    gf[ix] = torch.autograd.grad(full.sum(), bias)[0].detach()
                    estimated[ix] = torch.stack((dense.detach(), reward_return.detach(), value.detach()), -1)
            if not torch.isfinite(gd).all() or not torch.isfinite(gf).all():
                raise FloatingPointError('Nonfinite diagnostic gradient')
            direction = gf / gf.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
            offsets[:, direction_start+2*m] = args.direction_radius*direction
            offsets[:, direction_start+2*m+1] = -args.direction_radius*direction
            dense_grads.append(gd); full_grads.append(gf); predictions.append(estimated)
            names.append(dict(variant=saved['report']['variant'], seed=saved['report']['seed'],
                              checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
            print('BPTT', checkpoint.name, 'dense norm', gd.norm().item(), 'full norm', gf.norm().item(), flush=True)
            del model_agent
        torch.manual_seed(args.seed + 2)
        for r in range(2):
            direction = torch.randn(base_count, 26, device=env.device)
            direction = direction / direction.square().mean(-1, keepdim=True).sqrt()
            col = direction_start + 2*len(args.models) + 2*r
            offsets[:, col] = args.direction_radius*direction; offsets[:, col+1] = -args.direction_radius*direction
        std = torch.stack([p.std for p in agent.bundle.policies])[labels]
        offsets = (offsets * std[:, None]).reshape(n, 26)
        alive = ~warm_boundary; boundary = warm_boundary.clone()
        dense_native = torch.zeros(n, device=env.device); reward_native = torch.zeros_like(dense_native)
        discount = 1.
        with torch.no_grad():
            for _ in range(cfg['imagination_horizon']):
                before = adapter.capture(env)
                action = agent.bundle.act_frame(before, torch.ones_like(dense_native), deterministic=True) + offsets
                action[~alive] = env.base.targets[~alive] / env.scale[env.stage[~alive]]
                reward, success, failed, timeout, info = env.advance(action)
                record = make_record(adapter, before, env, reward, success, failed, timeout, info)
                cost = adapter.command(action, before['stage'])[1]
                dense_native += discount * alive * (.1*record['dense'] - cost)
                reward_native += discount * alive * reward
                boundary |= record['boundary']; alive &= ~record['boundary']; discount *= cfg['gamma']
            final = adapter.capture(env); values = torch.zeros_like(reward_native)
            for k, policy in enumerate(agent.bundle.policies):
                mask = final['stage'] == k; sub = {key: value[mask] for key, value in final.items()}
                values[mask] = policy.value(adapter.critic_input(sub, k), target=True)
            full_native = reward_native + discount * alive * values
    finally:
        unguard(env, original)
    if attempted: raise AssertionError('Object state written during a native probe')
    dense_native = dense_native.reshape(base_count, groups); full_native = full_native.reshape(base_count, groups)
    boundary = boundary.reshape(base_count, groups)
    eligible = (~boundary.any(-1)) & (position_spread.amax(-1) < .002) & (joint_spread.amax(-1) < .01) & (context_spread.amax(-1) < 1e-4)
    fd_dense, fd_full = [], []
    for e, radius in enumerate(args.fd_radius):
        part = slice(2+52*e, 2+52*(e+1))
        d, f = dense_native[:, part].reshape(base_count, 26, 2), full_native[:, part].reshape(base_count, 26, 2)
        fd_dense.append((d[:, :, 0]-d[:, :, 1])/(2*radius)); fd_full.append((f[:, :, 0]-f[:, :, 1])/(2*radius))
    fd_dense = torch.stack(fd_dense); fd_full = torch.stack(fd_full)
    dense_grads = torch.stack(dense_grads); full_grads = torch.stack(full_grads)

    def cosine(left, right):
        return torch.nn.functional.cosine_similarity(left, right, dim=-1, eps=1e-12)

    def stats(value, mask):
        value = value[mask].detach().cpu().float()
        if not len(value): return dict(n=0, mean=None, ci95=None)
        g = torch.Generator().manual_seed(args.seed + 3)
        means = value[torch.randint(len(value), (2000, len(value)), generator=g)].mean(-1)
        return dict(n=len(value), mean=float(value.mean()), median=float(value.median()),
                    positive_fraction=float((value > 0).float().mean()),
                    ci95=[float(torch.quantile(means, q)) for q in (.025, .975)])

    rows = {}
    for k in range(4):
        mask = (labels == k) & eligible; all_mask = labels == k
        row = dict(candidates=int(all_mask.sum()), eligible=int(mask.sum()),
            zero_bias_dense_difference=stats((dense_native[:, 0]-dense_native[:, 1]).abs(), all_mask),
            zero_bias_full_difference=stats((full_native[:, 0]-full_native[:, 1]).abs(), all_mask),
            pre_probe_position_spread_m=stats(position_spread.amax(-1), all_mask),
            pre_probe_joint_spread_rad=stats(joint_spread.amax(-1), all_mask),
            fd_dense_radius_cosine=stats(cosine(fd_dense[0], fd_dense[1]), mask),
            fd_full_radius_cosine=stats(cosine(fd_full[0], fd_full[1]), mask), models=[])
        for m, name in enumerate(names):
            plus, minus = full_native[:, direction_start+2*m], full_native[:, direction_start+2*m+1]
            dp, dm = dense_native[:, direction_start+2*m], dense_native[:, direction_start+2*m+1]
            row['models'].append(dict(**name,
                dense_gradient_cosine=[stats(cosine(dense_grads[m], fd_dense[e]), mask) for e in range(2)],
                full_gradient_cosine=[stats(cosine(full_grads[m], fd_full[e]), mask) for e in range(2)],
                native_full_change=stats(plus-full_native[:, 0], mask),
                native_dense_change=stats(dp-dense_native[:, 0], mask),
                native_full_plus_minus=stats(plus-minus, mask),
                native_dense_plus_minus=stats(dp-dm, mask)))
        row['random_directions'] = []
        for r in range(2):
            col = direction_start + 2*len(args.models) + 2*r
            row['random_directions'].append(dict(
                full_change=stats(full_native[:, col]-full_native[:, 0], mask),
                dense_change=stats(dense_native[:, col]-dense_native[:, 0], mask)))
        rows[k] = row
    report = dict(protocol='Paired native action-bias probe; common frozen policy/critic; not convergence evidence',
        seed=args.seed, models=names, physical_worlds=n, base_states=base_count, clones_per_state=groups,
        warmup=args.warmup, horizon=cfg['imagination_horizon'], fd_radii_std=args.fd_radius,
        direction_radius_rms_std=args.direction_radius, neural_inference='FP32 for every condition and native control',
        eligibility='No boundary in any clone; warm position spread <2mm, joint RMS spread <.01rad, context <1e-4',
        finite_difference_limitation='Contact changes and floating point noise make local FD scale-dependent; inspect duplicate/radius controls',
        objective='discounted dense reward; and native reward + common EMA critic at H (separate comparisons)',
        object_write_attempts=len(attempted), bank_sha256=receipt['bank_sha256'], stages=rows)
    atomic_json(args.output / 'gradient-report.json', report)
    torch.save(dict(initial=base, labels=labels, eligible=eligible, offsets=offsets,
        dense_native=dense_native, full_native=full_native, boundary=boundary,
        dense_gradients=dense_grads, full_gradients=full_grads, fd_dense=fd_dense, fd_full=fd_full,
        predictions=torch.stack(predictions), position_spread=position_spread, joint_spread=joint_spread), args.output / 'raw-probe.pt')
    print('NATIVE GRADIENT PROBE', {k: dict(eligible=r['eligible'], radius_cosine=r['fd_dense_radius_cosine']['mean']) for k, r in rows.items()}, flush=True)


if __name__ == '__main__': main()
