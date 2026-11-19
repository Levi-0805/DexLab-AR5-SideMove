"""Fixed-data contact-model fits and paired native trials of actual BPTT updates."""

import gzip
import hashlib
from pathlib import Path
import time

import torch

from ar5 import ROOT
from .adapter import Adapter
from .contact import ContactAdapter, fixture_rows
from .networks import Bundle


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def open_checkpoint(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as f:
            return torch.load(f, map_location='cpu', weights_only=False)
    return torch.load(path, map_location='cpu', mmap=True, weights_only=False)


def native_setup(a, settings, n):
    from ..env import JointEnv
    from ..runner import load_banks

    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    parent = open_checkpoint(a.checkpoint)
    bank, receipt = load_banks(ROOT / settings['bank_path'])
    if (
        parent['manifest']['bank_sha256'] != receipt['bank_sha256']
        or parent['manifest'].get('ppo_updates') != 0
    ):
        raise ValueError('Expected a pure BPTT parent on this native bank')
    env = JointEnv(n, a.device, a.seed, holding_ready=bank['holding_ready'])
    if env.base.robot.joint_names != bank['joint_names']:
        raise ValueError('Joint order differs')
    adapter = ContactAdapter(
        env.base.ids, env.base.limits, env.scale, settings['arm_step_rad'], settings['hand_step_rad']
    )
    raw = Bundle(
        Adapter(env.base.ids, env.base.limits, env.scale),
        env.ready,
        env.initial_std,
        parent['manifest']['config']['seed'],
        parent['manifest']['config']['amp'],
    ).to(env.device)
    raw.load_state_dict(parent['agent']['bundle'])
    return parent, bank, receipt, env, adapter, raw


def reference_actor(path, receipt, env):
    from ..ppo import IndependentBundle

    checkpoint = open_checkpoint(path)
    if checkpoint['manifest']['bank_sha256'] != receipt['bank_sha256']:
        raise ValueError('Reference actor uses a different reset bank')
    teacher = IndependentBundle(
        env.observation_dim,
        env.ready,
        env.scale,
        env.initial_std,
        compact_actor=checkpoint['manifest'].get('compact_actor', False),
    ).to(env.device)
    missing, extra = teacher.load_state_dict(checkpoint['model'], strict=False)
    if extra or any('.actor.' in k or '.norm.' in k for k in missing):
        raise ValueError('Incomplete reference actor')
    return teacher, checkpoint


@torch.no_grad()
def collect(a, cfg):
    from ..bootstrap import guards, unguard
    from ..runner import atomic_json, save
    from .runner import make_record

    n = a.num_envs or cfg['collect_envs']
    steps = a.steps or cfg['collect_steps']
    if n < 64 or steps < cfg['wm_window']:
        raise ValueError('Need at least 64 worlds and a full model window')
    parent, bank, receipt, env, ad, base = native_setup(a, cfg, n)
    teacher, teacher_ck = reference_actor(a.teacher, receipt, env)
    dev = env.device
    ids = torch.arange(n, device=dev)
    stage = ids % 2
    mode = (ids // 2) % 8
    train_worlds = (n * 4 // 5) // 16 * 16
    g = torch.Generator().manual_seed(a.seed + 700)
    pools = {
        (k, val): fixture_rows(bank, k, 'model_validation' if val else 'train')
        for k in (0, 1)
        for val in (False, True)
    }
    switched = torch.zeros(n, device=dev, dtype=torch.bool)
    fixture = torch.zeros(n, dtype=torch.long, device=dev)

    def reset(w):
        states = torch.empty((len(w), bank['seeds'].shape[-1]))
        for k in (0, 1):
            for val in (False, True):
                mask = (stage[w] == k) & ((w >= train_worlds) == val)
                count = int(mask.sum())
                if not count:
                    continue
                pool = pools[k, val]
                ix = pool[torch.randint(len(pool), (count,), generator=g)]
                states[mask.cpu()] = bank['seeds'][k, ix]
                fixture[w[mask]] = ix.to(dev)
        env.restore(states, w, stage[w])
        switched[w] = False

    reset(ids)
    data = {}
    won = torch.zeros((2, 2, 8), dtype=torch.long, device=dev)
    began = time.monotonic()
    writes = 0
    for t in range(steps):
        state = env.state()
        f = ad.capture(env, state)
        proposed = base.act_frame(f, env.noise_factor(state), deterministic=True)
        noise = torch.randn_like(proposed) * env.initial_std[stage]
        bounded = ad.policy_action(f, proposed + noise * (mode == 7)[:, None] * 0.40)
        expert = teacher.act(env.observation(state), env.noise_factor(state), True)[0]
        # Switch inside the contact manoeuvre to collect genuine near-misses and losses.
        switched |= ((mode == 3) & (env.base.dwell >= 1)) | (
            (mode == 4) & (env.opened | ((stage == 0) & (state['com_edge'] > -0.035)))
        )
        use_teacher = (mode < 3) | (((mode == 3) | (mode == 4)) & ~switched)
        action = torch.where(
            use_teacher[:, None], expert, torch.where((mode == 5)[:, None], proposed, bounded)
        )
        orig, attempted = guards(env)
        try:
            reward, success, fail, timeout, info = env.advance(action)
        finally:
            unguard(env, orig)
        writes += len(attempted)
        row = make_record(ad, f, env, reward, success, fail, timeout, info)
        if not row['valid'].bool().all():
            raise FloatingPointError('Invalid physical transition')
        # Only seven process variables are live in Push/Open. Restore zero Hold history on reads.
        row['aux'] = row['aux'][:, :7]
        row['next_aux'] = row['next_aux'][:, :7]
        row['fixture'] = fixture
        row['teacher'] = use_teacher
        for key, value in row.items():
            if key not in data:
                data[key] = torch.empty((steps, *value.shape), dtype=value.dtype)
            data[key][t].copy_(value)
        won.view(-1).index_add_(
            0, (ids >= train_worlds).long() * 16 + stage * 8 + mode, row['success'].long()
        )
        ended = row['boundary'].nonzero().flatten()
        if len(ended):
            reset(ended)
        if (t + 1) % 64 == 0:
            print('CONTACT COLLECTION', t + 1, won.sum((0, 2)).tolist(), flush=True)
    if writes:
        raise AssertionError('Physical rollout moved an object explicitly')
    manifest = dict(
        version=2,
        arm_step_rad=cfg['arm_step_rad'],
        hand_step_rad=cfg['hand_step_rad'],
        seed=a.seed,
        train_worlds=train_worlds,
        worlds=n,
        steps=steps,
        transitions=n * steps,
        bank_sha256=receipt['bank_sha256'],
        parent_sha256=file_sha(a.checkpoint),
        parent_iteration=parent['iteration'],
        teacher_sha256=file_sha(a.teacher),
        teacher_iteration=teacher_ck['iteration'],
        wins_by_split_stage_mode=won.cpu().tolist(),
        collection_seconds=time.monotonic() - began,
        object_write_attempts=writes,
        model_validation='bucket 8, train 0–7; fixture content hash; official holdout excluded',
        modes=[
            'teacher',
            'teacher',
            'teacher',
            'teacher_until_gate',
            'teacher_until_contact',
            'legacy',
            'bounded',
            'bounded_noisy',
        ],
    )
    save(
        a.output / 'data.pt',
        dict(
            manifest=manifest,
            data=data,
            active_ids=ad.ids.cpu(),
            limits=ad.limits.cpu(),
            scale=ad.scale.cpu(),
            ready=env.ready.cpu(),
            std=env.initial_std.cpu(),
        ),
    )
    atomic_json(a.output / 'collection.json', manifest)


def offline_setup(a, settings):
    from ...kinematics import arm
    from .agent import Agent
    from .contact import ContactRewards
    from .contact_replay import ContactReplay

    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    parent = open_checkpoint(a.checkpoint)
    payload = open_checkpoint(a.data)
    manifest = payload['manifest']
    if (
        manifest['parent_sha256'] != file_sha(a.checkpoint)
        or parent['manifest'].get('ppo_updates') != 0
        or parent['manifest']['bank_sha256'] != manifest['bank_sha256']
    ):
        raise ValueError('Archive and pure BPTT parent do not match')
    device = torch.device(a.device)
    ad = ContactAdapter(
        payload['active_ids'].tolist(),
        payload['limits'].to(device),
        payload['scale'].to(device),
        settings['arm_step_rad'],
        settings['hand_step_rad'],
    )
    cfg = dict(
        parent['manifest']['config'],
        wm_hidden=[a.width] * 3,
        wm_scope='shared',
        wm_lr=settings['wm_lr'],
        contact_loss_weight=settings['contact_loss_weight'],
        imagination_horizon_by_stage=[16, a.horizon, 8, 8],
        imagination_batch_size=settings['actor_batch'],
        actor_lr_by_stage=[settings['actor_lr']] * 4,
        actor_starts_include_exploration=False,
        bootstrap_gradient_weight_by_stage=[1.0, a.bootstrap, 1.0, 1.0],
    )
    rewards = ContactRewards(
        ad,
        [arm(side, device) for side in ('L', 'R')],
        cfg['open_force_readout'],
        settings['stability_gradient_weight'],
    )
    agent = Agent(ad, payload['ready'].to(device), payload['std'].to(device), cfg, device, rewards)
    agent.bundle.load_state_dict(parent['agent']['bundle'])
    replay = ContactReplay(payload, device, a.seed + 1)
    replay.verify_controls(ad, settings)
    return agent, replay


@torch.no_grad()
def fit_norms(agent, replay):
    stop = replay.train_worlds
    model = agent.model.for_stage(1)
    for i in range(0, replay.steps, 8):
        keys = ('s', 'next_s', 'c', 'stage', 'action', 'valid')
        rows = {k: replay.data[k][i : i + 8, :stop].flatten(0, 1) for k in keys}
        valid = rows.pop('valid').bool()
        rows = {k: v[valid] for k, v in rows.items()}
        cmd, _ = agent.adapter.command(rows['action'], rows['stage'])
        model.in_norm.update(agent.adapter.inputs(rows, cmd))
        model.out_norm.update(agent.adapter.targets(rows['s'], rows['next_s']))


@torch.no_grad()
def validate_contact(agent, window, stage):
    from .contact_replay import FRAME
    from .contact import contact_loss

    frame = {k: window[k][0] for k in FRAME}
    model = agent.model.for_stage(stage)
    for action in window['action']:
        old = frame
        frame, _, _, heads = model(old, action, agent.physical_rewards, stage)
    _, _, hard, _ = agent.physical_rewards.readout(stage, frame, action, old['aux'])
    truth = dict(frame, s=window['next_s'][-1])
    _, _, oracle, _ = agent.physical_rewards.readout(stage, truth, action, window['aux'][-1])
    gate = window['events'][-1, :, 0].bool()
    pos, neg = int(gate.sum()), int((~gate).sum())

    def rate(num, den):
        return float(num.sum()) / den if den else None

    return dict(
        positive=pos,
        negative=neg,
        tp=int((hard & gate).sum()),
        fp=int((hard & ~gate).sum()),
        recall=rate(hard & gate, pos),
        false_positive_rate=rate(hard & ~gate, neg),
        oracle_mismatches=int((oracle != gate).sum()),
        learned_head_recall=rate((heads[:, 1] >= 0) & gate, pos),
        contact_error=float(contact_loss(frame['s'], truth['s'], frame['c']).mean()),
        position_rmse_m=float((frame['s'][:, 92:95] - truth['s'][:, 92:95]).square().mean().sqrt()),
        speed_rmse_m_s=float((frame['s'][:, 101:104] - truth['s'][:, 101:104]).square().mean().sqrt()),
    )


def fit(a, settings):
    from ..storage import atomic_json, save
    from .agent import finite
    from torch.nn.utils import clip_grad_norm_

    agent, replay = offline_setup(a, settings)
    fit_norms(agent, replay)
    model, opt = agent.model.for_stage(1), agent.model_opt
    trials = {
        (k, h): replay.validation_window(k, h, 256, a.seed + 11 * k + h) for k in (0, 1) for h in (1, 8, 16)
    }
    best = float('inf')
    history = []
    started = time.monotonic()
    total = a.steps or settings['fit_steps']
    for i in range(1, total + 1):
        k = (i - 1) % 2
        batch = replay.windows(settings['fit_batch'], settings['wm_window'], stage=k)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = agent.model_loss(batch, k)
        finite('contact-model loss', loss)
        loss.backward()
        finite('contact-model gradient', clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        if i % settings['validation_every'] and i != total:
            continue
        evaluations = {f'{k}-{h}': validate_contact(agent, batch, k) for (k, h), batch in trials.items()}
        scores = []
        for h in (1, 8, 16):
            e = evaluations[f'1-{h}']
            if e['positive'] == 0 or e['negative'] == 0:
                raise ValueError('Validation lacks positive or negative Open gates')
            if e['oracle_mismatches'] > 0.01 * (e['positive'] + e['negative']):
                raise ValueError(f'Native Open predicate reconstruction differs: {e}')
            scores.append((1 - e['recall'] + e['false_positive_rate']) / 2 + 0.05 * e['contact_error'])
        score = sum(scores) / len(scores)
        row = dict(
            step=i,
            loss=float(loss.detach()),
            elapsed_s=time.monotonic() - started,
            open_selection_score=score,
            by_stage_horizon=evaluations,
        )
        history.append(row)
        atomic_json(a.output / 'history.json', history)
        if score < best:
            best = score
            save(
                a.output / 'model.pt',
                dict(
                    model=model.state_dict(),
                    width=a.width,
                    step=i,
                    audit=row,
                    parent_sha256=replay.manifest['parent_sha256'],
                    seed=a.seed,
                    data_sha256=file_sha(a.data),
                    arm_step_rad=settings['arm_step_rad'],
                    hand_step_rad=settings['hand_step_rad'],
                ),
            )
        print('CONTACT FIT', a.width, i, round(score, 4), evaluations['1-16'], flush=True)


@torch.no_grad()
def apply_delta(actor, base, delta, scale):
    actor.load_state_dict({k: v + scale * delta[k].to(v.device) for k, v in base.items()})


def propose(a, settings):
    from ..storage import atomic_json, save
    import copy

    model = open_checkpoint(a.model)
    a.width = model['width']
    agent, replay = offline_setup(a, settings)
    if (
        file_sha(a.data) != model['data_sha256']
        or replay.manifest['parent_sha256'] != model['parent_sha256']
        or any(model[k] != settings[k] for k in ('arm_step_rad', 'hand_step_rad'))
    ):
        raise ValueError('Fitted dynamics and policy data belong to different experiments')
    agent.model.for_stage(1).load_state_dict(model['model'])
    agent.adapter.absolute_policy = a.absolute_policy
    if a.absolute_policy:
        replay.policy_mode = 5
    policy = agent.bundle.policies[1]
    base = copy.deepcopy(policy.actor.state_dict())
    calibration = replay.starts(1, 1024)
    obs = agent.adapter.observation(calibration, 1)

    def motor_action():
        proposal = agent.adapter.policy_action(calibration, policy(obs))
        executed, _ = agent.adapter.command(proposal, calibration['stage'])
        return executed / agent.adapter.scale[calibration['stage']]

    with torch.no_grad():
        old_command = motor_action()
    began = time.monotonic()
    for _ in range(settings['critic_steps']):
        critic = agent.fit_critics(replay, stages=(1,))[1]
    start_pools = replay.prioritize_learner_contact() if a.contact_starts else None
    changes = []
    for _ in range(a.steps or settings['actor_steps']):
        changes.append(agent.improve(replay, ready=[False, True, False, False])[1])
    delta = {k: v - base[k] for k, v in policy.actor.state_dict().items()}

    @torch.no_grad()
    def distance(scale):
        apply_delta(policy.actor, base, delta, scale)
        command = motor_action()
        return float(((command - old_command) / policy.std.clamp_min(0.001)).square().mean().sqrt())

    def max_distance(scale):
        return max(distance(scale), distance(-scale))

    factor = 1.0
    if max_distance(factor) > settings['max_block_action_rms_std']:
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = (lo + hi) * 0.5
            if max_distance(mid) > settings['max_block_action_rms_std']:
                hi = mid
            else:
                lo = mid
        factor = lo
    meta = dict(
        stage='Open',
        seed=a.seed,
        horizon=a.horizon,
        bootstrap=a.bootstrap,
        width=a.width,
        model_step=model['step'],
        model_sha256=file_sha(a.model),
        parent_sha256=model['parent_sha256'],
        data_sha256=model['data_sha256'],
        arm_step_rad=settings['arm_step_rad'],
        hand_step_rad=settings['hand_step_rad'],
        fraction=factor,
        elapsed_s=time.monotonic() - began,
        forward_action_rms_std=distance(factor),
        reverse_action_rms_std=distance(-factor),
        actor_updates=agent.policy_updates[1],
        critic_updates=agent.critic_updates[1],
        ppo_updates=0,
        teacher_actor_rows=0,
        absolute_policy=a.absolute_policy,
        learner_contact_start_counts=start_pools,
        critic=critic,
        actor=changes,
    )
    if meta['actor_updates'] == 0 or factor == 0:
        raise ValueError('No executable BPTT policy update')
    save(
        a.output / 'candidate.pt',
        dict(delta={k: (v * factor).cpu() for k, v in delta.items()}, manifest=meta),
    )
    atomic_json(a.output / 'proposal.json', meta)
    print(
        'OPEN BPTT',
        a.width,
        a.bootstrap,
        a.horizon,
        meta['actor_updates'],
        meta['forward_action_rms_std'],
        meta['reverse_action_rms_std'],
        flush=True,
    )


@torch.no_grad()
def evaluate(a, settings):
    from ..bootstrap import guards, unguard
    from ..state import capture
    from ..storage import atomic_json, save

    n = a.num_envs or settings['eval_envs']
    parent, bank, receipt, env, ad, raw = native_setup(a, settings, n)
    parent_sha = file_sha(a.checkpoint)
    teacher = None
    if a.reference_control:
        teacher, _ = reference_actor(a.teacher, receipt, env)
    if a.sign and not a.candidate:
        raise ValueError('A signed trial needs a BPTT candidate')
    candidate_sha = None
    absolute = a.absolute_parent
    if a.sign:
        candidate = open_checkpoint(a.candidate)
        m = candidate['manifest']
        absolute = m.get('absolute_policy', False)
        if (
            m['parent_sha256'] != parent_sha
            or m['ppo_updates'] != 0
            or any(m[k] != settings[k] for k in ('arm_step_rad', 'hand_step_rad'))
        ):
            raise ValueError('Candidate incompatible with native baseline')
        actor = raw.policies[1].actor
        apply_delta(actor, actor.state_dict(), candidate['delta'], a.sign)
        candidate_sha = file_sha(a.candidate)
    pool = fixture_rows(bank, 1, a.fold)
    source = bank['holdout' if a.fold == 'test' else 'seeds'][1]
    g = torch.Generator().manual_seed(a.seed + 111)
    seen = set()
    chosen = []
    for row in pool[torch.randperm(len(pool), generator=g)].tolist():
        digest = hashlib.sha256(source[row].numpy().tobytes()).digest()
        if digest in seen:
            continue
        chosen.append(row)
        seen.add(digest)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise ValueError(f'Only {len(chosen)} distinct fixtures in this fold for {n} worlds')
    ids = torch.arange(n, device=env.device)
    env.restore(source[chosen], ids, torch.ones_like(ids))
    start_sha = hashlib.sha256(capture(env.base, ids).numpy().tobytes()).hexdigest()
    active = torch.ones_like(ids, dtype=torch.bool)
    won = torch.zeros_like(active)
    opened = won.clone()
    failed = won.clone()
    timed_out = won.clone()
    ret = torch.zeros(n, device=env.device)
    dwell = torch.zeros_like(ids)
    duration = dwell.clone()
    bilateral_run = dwell.clone()
    max_bilateral = dwell.clone()
    latched_contact_steps = dwell.clone()
    max_latched_contact = dwell.clone()
    # Attribute failure on post-latch bilateral rows to the actual native thresholds.
    criterion_names = (
        'fingers',
        'centroid',
        'gap',
        'right_down',
        'roll_tilt',
        'edge',
        'platform',
        'speed',
        'spin',
        'pose',
        'collisions',
    )
    misses = torch.zeros(len(criterion_names), device=env.device, dtype=torch.long)
    eligible_rows = 0

    began = time.monotonic()
    original, attempted = guards(env)
    try:
        for t in range(int(env.max_steps[1])):
            state = env.state()
            frame = ad.capture(env, state)
            if teacher is None:
                proposal = raw.act_frame(frame, env.noise_factor(state), deterministic=True)
            else:
                proposal = teacher.act(env.observation(state), env.noise_factor(state), True)[0]
            act = (
                proposal
                if absolute or a.reference_control == 'absolute'
                else ad.policy_action(frame, proposal)
            )
            act = torch.where(active[:, None], act, env.base.targets / env.scale[env.stage])
            reward, success, fail, timeout, info = env.advance(act)
            if not torch.isfinite(reward[active]).all():
                raise FloatingPointError('Invalid active native reward')
            s = info['state']
            bilateral = (s['bottom_load'] > s['weight'][:, None] * s['pos'].new_tensor([0.07, 0.10])).all(1)
            bilateral_run = torch.where(bilateral & active, bilateral_run + 1, 0)
            max_bilateral = torch.maximum(max_bilateral, bilateral_run)
            if a.fold == 'test':
                contact = active & env.opened & bilateral
                latched_contact_steps = torch.where(contact, latched_contact_steps + 1, 0)
                max_latched_contact = torch.maximum(max_latched_contact, latched_contact_steps)
                criteria = (
                    (s['finger_count'] >= 1).all(-1),
                    (s['support_x'].abs() < 0.10).all(-1),
                    (s['left_gap'] > 0.020) & (s['left_gap'] < 0.065),
                    (s['right_down'] > 0.015) & (s['right_down'] < 0.085),
                    (s['roll'] > 0.04) & (s['tilt'] < 0.23),
                    (s['com_edge'] > 0.004) & (s['com_edge'] < 0.120),
                    s['platform_load'] > 0.10 * s['weight'],
                    s['speed'] < 0.08,
                    s['spin'] < 0.5,
                    (s['x_error'].abs() < 0.045) & (s['yaw'].abs() < 0.18),
                    (s['body_force'] < 2) & (s['arm_table_force'] < 2) & (s['hand_table_force'].sum(-1) < 3),
                )
                misses += (contact[:, None] & ~torch.stack(criteria, 1)).sum(0)
                eligible_rows += int(contact.sum())

            dwell = torch.maximum(dwell, torch.where(active, env.base.dwell, 0))
            ret += torch.where(active, reward * (parent['manifest']['config']['gamma'] ** t), 0.0)
            duration += active.long()
            opened |= active & env.opened
            won |= active & success & ~fail
            failed |= active & fail
            timed_out |= active & timeout & ~success & ~fail
            active &= ~(success | fail | timeout)
            if not active.any():
                break
    finally:
        unguard(env, original)
    if active.any() or attempted:
        raise RuntimeError('Incomplete or externally altered native rollout')
    rows = dict(
        fixture=torch.tensor(chosen),
        native_return=ret.cpu(),
        success=won.cpu(),
        failed=failed.cpu(),
        timeout=timed_out.cpu(),
        opened=opened.cpu(),
        max_dwell=dwell.cpu(),
        max_bilateral=max_bilateral.cpu(),
        steps=duration.cpu(),
    )
    result = dict(
        fold=a.fold,
        seed=a.seed,
        sign=a.sign,
        worlds=n,
        parent_sha256=parent_sha,
        bank_sha256=receipt['bank_sha256'],
        candidate_sha256=candidate_sha,
        initial_physics_sha256=start_sha,
        fixture_sha256=hashlib.sha256(source[chosen].numpy().tobytes()).hexdigest(),
        successes=int(won.sum()),
        failed=int(failed.sum()),
        timed_out=int(timed_out.sum()),
        opened=int(opened.sum()),
        native_return=float(ret.mean()),
        max_dwell=int(dwell.max()),
        mean_dwell=float(dwell.float().mean()),
        gate_ever=int((dwell > 0).sum()),
        bilateral_ever=int((max_bilateral > 0).sum()),
        mean_bilateral_steps=float(max_bilateral.float().mean()),
        elapsed_s=time.monotonic() - began,
        object_write_attempts=len(attempted),
    )
    controller = 'absolute_parent' if absolute else 'bounded'
    result.update(
        controller=controller if a.reference_control is None else 'reference_' + a.reference_control,
        arm_step_rad=settings['arm_step_rad'],
        hand_step_rad=settings['hand_step_rad'],
    )
    if teacher is not None:
        result['teacher_sha256'] = file_sha(a.teacher)
    if a.fold == 'test':
        rows['max_latched_bilateral'] = max_latched_contact.cpu()
        result.update(
            latched_bilateral_ever=int((max_latched_contact > 0).sum()),
            latched_bilateral_rows=eligible_rows,
            missed_criteria=dict(zip(criterion_names, misses.tolist())),
        )
    save(a.output / 'episodes.pt', rows)
    atomic_json(a.output / 'native.json', result)
    print('OPEN PHYSX', result, flush=True)


@torch.no_grad()
def audit_data(a, settings):
    """Contact coverage and actuator increments on native trajectories used for the model."""
    from ..storage import atomic_json
    from .contact_replay import FRAME

    agent, replay = offline_setup(a, settings)
    data, ad = replay.data, agent.adapter
    w = torch.arange(replay.worlds, device=replay.device)
    modes = (w // 2) % 8
    arms = torch.arange(26, device=replay.device) % 13 < 7
    result = {}
    q = torch.tensor([0.50, 0.90, 0.99], device=replay.device)
    for stage in (0, 1):
        stage_rows = (data['stage'] == stage) & (w >= replay.train_worlds) & data['valid'].bool()
        result[stage] = {}
        for label, modes_mask in [
            ('teacher', modes < 3),
            ('switch', (modes == 3) | (modes == 4)),
            ('legacy', modes == 5),
            ('bounded', modes == 6),
            ('bounded_noise', modes == 7),
        ]:
            mask = stage_rows & modes_mask
            s = data['next_s'][mask]
            weight = data['c'][mask][:, 7] * 9.81
            bilateral = (s[:, 107:109] > weight[:, None] * s.new_tensor([0.07, 0.10])).all(-1)
            latched = data['next_aux'][mask][:, 4].bool()
            t, world = mask.nonzero().unbind(1)
            inc = (data['action'][mask] * ad.scale[stage]).clamp(ad.limits[:, 0], ad.limits[:, 1]) - data[
                'target'
            ][mask]
            row = dict(
                rows=len(s),
                terminals=int(data['boundary'][mask].sum()),
                successes=int(data['success'][mask].sum()),
                gate=int(data['events'][mask][:, 0].sum()),
                latched=int(latched.sum()),
                latched_bilateral=int((latched & bilateral).sum()),
                latched_bilateral_slow=int(
                    (
                        latched
                        & bilateral
                        & (s[:, 101:104].norm(dim=1) < 0.08)
                        & (s[:, 104:107].norm(dim=1) < 0.5)
                    ).sum()
                ),
            )
            for part, joints in [('arm', arms), ('hand', ~arms)]:
                limits = ad.step_limit[joints]
                delta = inc[:, joints].abs()
                row[part + '_delta_rad_quantiles'] = delta.flatten().quantile(q).tolist()
                row[part + '_exceeds_limit_fraction'] = float((delta > limits + 1e-5).float().mean())
            if label == 'bounded':
                batch = replay._read(t, world, 1)
                f = {k: batch[k][0] for k in FRAME}
                policy = agent.bundle.policies[stage]
                proposal = policy(ad.observation(f, stage))
                relative = (proposal * ad.scale[stage] - f['target']) / ad.step_limit
                derivative = (1 + relative.square()).pow(-1.5)
                for part, joints in [('arm', arms), ('hand', ~arms)]:
                    row[part + '_proposal_local_slope_quantiles'] = (
                        derivative[:, joints].flatten().quantile(q).tolist()
                    )
            result[stage][label] = row
    atomic_json(a.output / 'coverage.json', result)
