"""Native collection and evaluations; only learning runs in the surrogate."""
import hashlib
import json
from pathlib import Path
import signal
import time
import torch

from ar5 import ROOT
from ..bank import ResetBank
from ..state import capture
from ..env import JointEnv
from ..runner import load_banks, atomic_json, save
from ..evaluation import evaluate, score
from .. import holding
from ...stage2_probe.logic import natural_open
from ...stage1_probe.logic import command_limit_cost
from .adapter import Adapter, POLICY_DIMS, OBS_SCHEMA
from .agent import Agent
from .replay import Replay
from .networks import collection_noise, ExplorationNoise
from .rewards import PhysicalRewards


class EvaluationBundle:
    def __init__(self, agent, env):
        self.agent, self.env = agent, env

    def act(self, obs, factor, deterministic=False):
        frame = self.agent.adapter.capture(self.env)
        if not deterministic:
            factor = factor * torch.as_tensor(self.agent.cfg['exploration_scale_by_stage'], device=factor.device)[frame['stage']]
        return (self.agent.bundle.act_frame(frame, factor, deterministic),)


def make_record(adapter, before, env, reward, success, failed, timeout, info):
    after = adapter.capture(env, info['state'])
    state = info['state']
    hard, soft = holding.gates(state)
    events = torch.stack((info['gate'], failed, hard, soft, natural_open(state)), -1).float()
    raw = env.base.actions * env.scale[before['stage']]
    command_cost = command_limit_cost((raw - env.base.targets).abs())
    terminal = 40 * success.float() - 3 * (failed | (timeout & ~success)).float()
    valid = torch.isfinite(after['s']).all(-1) & torch.isfinite(reward)
    valid &= torch.isfinite(before['s']).all(-1)
    # Diverged rows never enter normalizer statistics or a model loss.
    next_s = torch.where(valid[:, None], after['s'], before['s'])
    dense = torch.where(valid, (reward - terminal + command_cost) / .1, 0.)
    return dict(before, next_s=next_s, next_aux=torch.where(valid[:, None], after['aux'], before['aux']),
                reward=torch.where(valid, reward, 0.).detach().clone(),
                action=env.base.actions.detach().clone(), dense=dense,
                events=events, boundary=success | failed | timeout, success=success & ~failed, valid=valid.float())


def run(args, cfg):
    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    # Keep native IK/geometry precision unchanged. Mixed precision is confined
    # to the neural MLPs; global TF32 breaks the fixture's 1 mm IK tolerance.
    payload, receipt = load_banks(ROOT / cfg['bank_path'])
    if payload['recipe'] != 'sidemove-joint-sidehold-v2': raise ValueError('SuperMimic uses the current SideHold-v2 contract')
    contact = cfg.get('contact')
    seeds, groups = payload['seeds'], payload['groups']
    allowed_origins = {}
    if contact:
        from .contact import fixture_rows, ContactAdapter, ContactRewards
        from .contact_replay import ContactReplay
        from .contact_experiment import file_sha, open_checkpoint
        seeds, groups = seeds.clone(), groups.clone()
        for k in (0, 1):
            allowed = allowed_origins[k] = fixture_rows(payload, k, 'train')
            ix = allowed[torch.arange(seeds.shape[1]) % len(allowed)]
            seeds[k], groups[k] = payload['seeds'][k, ix], payload['groups'][k, ix]
    bank = ResetBank(seeds, groups, seed=cfg['seed'])
    env = JointEnv(args.num_envs or cfg['num_envs'], args.device, cfg['seed'], bank, payload['holding_ready'])
    if env.base.robot.joint_names != payload['joint_names']: raise ValueError('Reset-bank joint order differs')
    adapter = Adapter(env.base.ids, env.base.limits, env.scale)
    physical_rewards = None
    curriculum_hash = None
    archive = None
    archive_hash = model_hash = None
    if contact:
        adapter = ContactAdapter(env.base.ids, env.base.limits, env.scale, contact['arm_step_rad'], contact['hand_step_rad'])
        physical_rewards = ContactRewards(adapter, env.base.arms, cfg['open_force_readout'], contact['stability_gradient_weight'])
        if args.contact_data and args.mode != 'evaluate':
            stored = open_checkpoint(args.contact_data)
            if stored['manifest']['bank_sha256'] != receipt['bank_sha256']:
                raise ValueError('Native contact archive uses a different reset bank')
            archive = ContactReplay(stored, env.device, cfg['seed'] + 1)
            archive.verify_controls(adapter, contact)
            archive_hash = file_sha(args.contact_data)
            del stored
    elif cfg.get('open_force_readout') is not None:
        physical_rewards = PhysicalRewards(adapter, env.base.arms, cfg['open_force_readout'])
    if cfg.get('push_start_fraction') and args.mode != 'evaluate':
        from ..curriculum import configure_push_starts
        curriculum_hash = configure_push_starts(env, args.push_starts, cfg['push_start_fraction'], receipt['bank_sha256'], allowed_origins.get(0))
    agent = Agent(adapter, env.ready, env.initial_std, cfg, env.device, physical_rewards)
    if contact and args.contact_model:
        fitted = open_checkpoint(args.contact_model)
        if (fitted['data_sha256'] != archive_hash or cfg['wm_hidden'] != [fitted['width']] * 3 or
                any(fitted[k] != contact[k] for k in ('arm_step_rad', 'hand_step_rad'))):
            raise ValueError('Contact-model width, controls or training archive differ')
        agent.model.for_stage(0).load_state_dict(fitted['model'])
        model_hash = file_sha(args.contact_model)
    source = sorted((ROOT / 'ar5').rglob('*.py')) + [ROOT / 'scripts/side_move/joint.py']
    source += [ROOT / 'assets/AR5/joint_config.json', ROOT / 'configs/SidePivotKinematics.json']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    manifest = dict(algorithm='supermimic_native_value_bptt_v4', recipe=cfg['recipe'], config=cfg,
                    source_sha256=hashes, bank_sha256=receipt['bank_sha256'],
                    gpu=torch.cuda.get_device_name(), num_envs=env.num_envs,
                    policy_input_dimensions=POLICY_DIMS, internal_observation_schema=OBS_SCHEMA,
                    actor_stage_onehot=False, independent_actors=4, independent_critics=4,
                    world_model_scope=agent.model.scope, world_models=len(agent.model.members),
                    world_model_sampling=cfg.get('wm_sampling', 'pooled'),
                    world_model_parameters=sum(p.numel() for p in agent.model.parameters()),
                    world_model_parameters_per_member=[sum(p.numel() for p in m.parameters()) for m in agent.model.members],
                    world_model_batch_budget='TOTAL across all stages; never multiplied by number of models',
                    world_model_routing='known native stage; stop at every stage boundary',
                    physics_hz=300, control_hz=50,
                    native_reward_and_success_unchanged=True, holding_contract=holding.CONTRACT,
                    pretrained_weights_loaded=False, copied_probe_weights=False,
                    critic_targets='Native deterministic-policy TD(lambda), EMA bootstrap, upper return bound 40.2',
                    collection='Interleaved 50% deterministic worlds; 50% stage-calibrated noise for dynamics coverage',
                    reward_head='learned native dense reward; analytic command cost and terminal outcomes',
                    model_events='learned gate/failure/hard-hold/soft-hold/natural-open; analytic dwell and 150-sample window',
                    references=dict(paper='https://arxiv.org/abs/2610.28480v2',
                        manipulation='https://github.com/emoPointer/supermimic_manipulation'),
                    resume_replay='replay is refilled after resume; optimizer, moments, counters, bank and RNG restored')
    if physical_rewards is not None:
        manifest.update(algorithm='sidemove_physical_bptt_v1', policy_optimizer='four independent frozen-world-model BPTT actors',
                        ppo_updates=0, actor_horizons=agent.horizons, push_starts_sha256=curriculum_hash,
                        collection='50% deterministic worlds, 50% stage-specific temporally correlated Gaussian controls',
                        reward_head='Push and Open use physical native dense formulas, Lift and Hold use learned native dense reward',
                        open_latch='Physical predicate on imagined state, fixed training-split upward-force calibration')
    if contact:
        manifest.update(algorithm='sidemove_contact_bptt_v1',contact_archive_sha256=archive_hash,
                        initial_dynamics_sha256=model_hash, pretrained_weights_loaded=bool(model_hash),
                        open_latch='Native upward force, signed contact centroid, physical gate and dwell',
                        teacher_use='Fixed PhysX trajectories, supervised dynamics only')
    output = args.output
    iteration = samples = 0; previous_elapsed = 0.
    # Each stage and source records real rows, completed episodes, successes, gate rows and Open latch rows.
    native_counts = torch.zeros((8, 5), dtype=torch.long, device=env.device)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
        old = saved['manifest']
        if old.get('algorithm') != manifest['algorithm'] or old['bank_sha256'] != receipt['bank_sha256']:
            raise ValueError('Checkpoint algorithm/reset bank differs')
        if args.mode == 'train' and (old['source_sha256'] != hashes or old['config'] != cfg):
            raise ValueError('Changed source/config requires a fresh experiment')
        if contact:
            if args.mode == 'train' and old['contact_archive_sha256'] != archive_hash:
                raise ValueError('Resumed dynamics archive differs')
            for key in ('contact_archive_sha256', 'initial_dynamics_sha256','pretrained_weights_loaded'):
                manifest[key] = old[key]
            if archive is not None:
                archive.rng.set_state(saved['contact_rng'].cpu())
        agent.load_state_dict(saved['agent'])
        iteration, samples = saved['iteration'], saved['samples']
        previous_elapsed = saved.get('elapsed', 0.)
        if 'native_counts' in saved:
            native_counts.copy_(saved['native_counts'])
        if args.mode == 'train' and old.get('push_starts_sha256') != curriculum_hash:
            raise ValueError('Checkpoint training curriculum differs')
        if args.mode == 'train':
            bank.load_state_dict(saved['bank'])
            torch.set_rng_state(saved['rng'].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    atomic_json(output / 'manifest.json', manifest)
    evaluation_bundle = EvaluationBundle(agent, env)
    if args.mode == 'evaluate':
        if not args.checkpoint: raise ValueError('Evaluation requires --checkpoint')
        skills, _ = evaluate(env, evaluation_bundle, payload, cfg['seed'] + 100000)
        chain, _ = evaluate(env, evaluation_bundle, payload, cfg['seed'] + 200000, chain=True)
        report = dict(iteration=iteration, elapsed=previous_elapsed, skills=skills, full_chain=chain)
        atomic_json(output / 'evaluation.json', report)
        print('SUPER EVAL', json.dumps(report), flush=True); return
    obs = env.reset(None if args.checkpoint else cfg['seed'])
    if args.mode == 'check':
        ids = torch.arange(env.num_envs, device=env.device)
        original = capture(env.base, ids)
        env.enter(ids, (env.stage + 1) % 4)
        if not torch.equal(original, capture(env.base, ids)): raise AssertionError('Handoff changed physics')
        env.reset(cfg['seed'])
        untouched = capture(env.base, ids[1:]); env.reset(ids=ids[:1])
        if not torch.equal(untouched, capture(env.base, ids[1:])): raise AssertionError('Partial reset changed other scenes')
    replay = Replay(cfg['replay_steps'], env.num_envs, env.device, cfg['validation_fraction'])
    stopping = False
    def stop(*unused):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    began = time.monotonic()
    def checkpoint(name):
        save(output / name, dict(agent=agent.state_dict(), bank=bank.state_dict(), iteration=iteration,
             samples=samples, native_counts=native_counts, manifest=manifest, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
             contact_rng=archive.rng.get_state() if archive is not None else None,
             elapsed=previous_elapsed + time.monotonic() - began))
    checkpoint('initial.pt' if not args.checkpoint else 'resumed.pt')
    atomic_json(output / 'fresh-start-proof.json', dict(checkpoint=str(args.checkpoint) if args.checkpoint else None,
        random_initialization=not bool(args.checkpoint or model_hash), random_actor_initialization=not bool(args.checkpoint),
        initial_dynamics_sha256=manifest.get('initial_dynamics_sha256'), probe_weights_loaded=False,
        actor_optimizer_states=[len(o.state) for o in agent.actor_opts],
        critic_optimizer_states=[len(o.state) for o in agent.critic_opts],
        model_optimizer_states=[len(o.state) for o in agent.model_opts],
        policy_updates=agent.policy_updates, model_updates=agent.model_updates))
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(output / 'tensorboard'))
    recent = []; recent_cohorts = []; best = (-1., -1., -1.); last_eval = None
    if args.checkpoint and (output / 'best.json').exists(): best = score(json.loads((output / 'best.json').read_text()))
    target_updates = args.updates or cfg['updates']
    if args.mode == 'check': target_updates = iteration + cfg.get('check_updates', 4)
    correlated = None
    if cfg.get('exploration_correlation_by_stage'):
        correlated = ExplorationNoise(env.scale, cfg['exploration_correlation_by_stage'])
    previous_boundary = None
    try:
        while iteration < target_updates and not stopping:
            tick = time.monotonic(); collection_start = tick; invalid_count = 0
            before = adapter.capture(env)
            count_keys, count_values = [], []
            for _ in range(cfg['collect_steps']):
                noise_scale = collection_noise(before['stage'], cfg['exploration_scale_by_stage'])
                noise = correlated.sample(before['stage'], previous_boundary) if correlated is not None else None
                action = agent.bundle.act_frame(before, env.noise_factor() * noise_scale, noise=noise)
                captured = []
                def observer(native_env, reward, success, failed, timeout, info):
                    captured.append(make_record(adapter, before, native_env, reward, success, failed, timeout, info))
                    if physical_rewards is not None:
                        count_keys.append(2 * before['stage'] + (native_env.bank_source == -2).long())
                        count_values.append(torch.stack((torch.ones_like(success), success | failed | timeout,
                            success & ~failed, info['gate'], native_env.opened & (before['stage'] == 1)), -1).long())
                env.transition_observer = observer
                obs, _, _, _ = env.step(action)
                record = captured[0]
                record['noise_scale'] = noise_scale
                previous_boundary = record['boundary']
                ended = record['boundary'].nonzero().flatten()
                if len(ended):
                    cohort = torch.stack((record['stage'][ended], record['success'][ended].long(),
                                          (noise_scale[ended] > 0).long()), -1)
                    recent_cohorts.extend(cohort.cpu().tolist())
                invalid_count += int((record['valid'] == 0).sum())
                if invalid_count > env.num_envs * cfg['collect_steps'] * .01:
                    raise FloatingPointError('More than 1% of collected transitions are nonfinite')
                # Reject nonfinite pre-states before attempting to normalize.
                if not torch.isfinite(record['s']).all(): raise FloatingPointError('Nonfinite pre-step state')
                replay.add(record)
                agent.observe(record, replay.train_worlds,
                              fit_actor_norm=iteration < cfg['warmup_iterations'])
                before = adapter.capture(env)
            env.transition_observer = None
            if count_keys:
                native_counts.index_add_(0, torch.cat(count_keys), torch.cat(count_values))
            torch.cuda.synchronize(); collect_seconds = time.monotonic() - collection_start
            fitting = time.monotonic()
            model_stats = agent.fit(replay, archive)
            torch.cuda.synchronize(); model_seconds = time.monotonic() - fitting
            policy_start = time.monotonic()
            critic_stats = agent.fit_critics(replay)
            ready_by_stage = model_stats['wm_ready_by_stage']
            model_ready = all(ready_by_stage)
            warmed = iteration >= cfg['warmup_iterations'] or args.mode == 'check'
            policy_stats = agent.improve(replay, ready_by_stage) if warmed else {}
            torch.cuda.synchronize(); policy_seconds = time.monotonic() - policy_start
            iteration += 1; samples += env.num_envs * cfg['collect_steps']
            for row in env.completed:
                recent.extend(zip(row['stage'].tolist(), row['success'].tolist(), row['source'].tolist(), row['group'].tolist()))
            env.completed.clear(); recent = recent[-32768:]
            recent_cohorts = recent_cohorts[-32768:]
            stages = {}
            for k in range(4):
                rows = [r for r in recent if r[0] == k]
                stages[k] = dict(episodes=len(rows), rolling_success=sum(r[1] for r in rows) / max(1, len(rows)),
                                 **critic_stats.get(k, {}), **policy_stats.get(k, {}))
                for name, mode in [('deterministic', 0), ('noisy', 1)]:
                    cohort = [r for r in recent_cohorts if r[0] == k and r[2] == mode]
                    stages[k][name + '_episodes'] = len(cohort)
                    stages[k][name + '_success_rate'] = sum(r[1] for r in cohort) / max(1, len(cohort))
            elapsed = previous_elapsed + time.monotonic() - began
            metrics = dict(iteration=iteration, samples=samples, elapsed=elapsed,
                           seconds=time.monotonic() - tick, collect_seconds=collect_seconds,
                           model_seconds=model_seconds, policy_seconds=policy_seconds,
                           real_transitions=env.num_envs * cfg['collect_steps'],
                           imagined_transitions=sum(agent.horizons[k] for k in policy_stats) * cfg['imagination_batch_size'],
                           model_ready=model_ready, warmup=not warmed, stages=stages,
                           replay_bytes=replay.bytes, replay_steps=replay.steps, invalid_transitions=invalid_count,
                           full_chain_training_attempts=env.chain_attempts, full_chain_training_successes=env.chain_successes,
                           gpu_allocated_mb=torch.cuda.memory_allocated() / 2**20,
                           gpu_free_mb=torch.cuda.mem_get_info()[0] / 2**20, **model_stats)
            if physical_rewards is not None:
                metrics.update(actor_updates_by_stage=list(agent.policy_updates), ppo_updates=0,
                               native_counts=native_counts.reshape(4, 2, 5).tolist())
            atomic_json(output / 'status.json', metrics)
            with (output / 'metrics.jsonl').open('a') as f: f.write(json.dumps(metrics) + '\n')
            for key, value in metrics.items():
                if isinstance(value, (int, float)): writer.add_scalar(key, value, iteration)
            for k, row in stages.items():
                for key, value in row.items(): writer.add_scalar(f'stage{k+1}/{key}', value, iteration)
            if iteration == 1 or iteration % 10 == 0:
                print('SUPER', iteration, 'sec', round(metrics['seconds'], 2),
                      'wm_val', round(model_stats['wm_val_state_loss'], 3),
                      'success', [round(stages[k]['rolling_success'], 3) for k in range(4)],
                      'actor_updates', agent.policy_updates, flush=True)
            # Periodic native evaluations count against the elapsed wall clock.
            due = cfg['eval_every'] and iteration % cfg['eval_every'] == 0
            if due or iteration in cfg.get('early_evaluations', []) or (args.mode == 'check' and iteration == target_updates):
                skills, obs = evaluate(env, evaluation_bundle, payload, cfg['seed'] + 100000)
                skills.update(iteration=iteration, elapsed=previous_elapsed + time.monotonic() - began)
                atomic_json(output / f'eval-{iteration}.json', skills); last_eval = skills
                decisions = agent.native_guard(skills)
                atomic_json(output / f'guard-{iteration}.json', dict(iteration=iteration, stages=decisions))
                if any(row['rollback'] for row in decisions):
                    checkpoint('recovered.pt')
                    skills, obs = evaluate(env, evaluation_bundle, payload, cfg['seed'] + 100000)
                    skills.update(iteration=iteration, elapsed=previous_elapsed + time.monotonic() - began,
                                  after_native_guard=True)
                    atomic_json(output / f'eval-recovered-{iteration}.json', skills)
                    print('NATIVE GUARD', iteration, json.dumps(decisions), flush=True)
                last_eval = skills
                if iteration % cfg['chain_eval_every'] == 0 or args.mode == 'check':
                    chain, obs = evaluate(env, evaluation_bundle, payload, cfg['seed'] + 200000, chain=True)
                    chain.update(iteration=iteration, elapsed=previous_elapsed + time.monotonic() - began)
                    atomic_json(output / f'chain-{iteration}.json', chain)
                    writer.add_scalar('evaluation/full_chain', chain['success_rate'], iteration)
                for k, row in skills['stages'].items(): writer.add_scalar(f'evaluation/stage{k+1}', row['successes']/row['candidates'], iteration)
                ranking = score(skills)
                if ranking > best:
                    best = ranking; checkpoint('best.pt'); atomic_json(output / 'best.json', skills)
                print('SUPER EVAL', iteration, json.dumps(skills), flush=True)
            if iteration % cfg['save_every'] == 0:
                checkpoint('latest.pt'); checkpoint(f'model-{iteration}.pt')
                for old in sorted(output.glob('model-*.pt'), key=lambda p:int(p.stem.split('-')[-1]))[:-2]: old.unlink()
            if torch.cuda.mem_get_info()[0] < cfg.get('min_free_gpu_gb', 1.) * 1024**3:
                print('Stopping own learner: free VRAM below configured reserve', flush=True); stopping = True
            if cfg.get('max_hours') and elapsed >= cfg['max_hours'] * 3600: stopping = True
        if args.mode == 'check':
            eligible = model_stats['wm_ready_by_stage'] if contact else [True]*4
            if any(ok and not count for ok, count in zip(eligible, agent.policy_updates)):
                raise AssertionError('A qualified actor did not update through the model')
            atomic_json(output / 'check.json', dict(policy_updates=agent.policy_updates,
                model_updates=agent.model_updates, ready_by_stage=eligible, policy_dimensions=POLICY_DIMS,
                native_evaluation=last_eval, finite=True, native_terminal_capture=True,
                handoff_physics_unchanged=True, partial_reset_isolated=True))
    finally:
        env.transition_observer = None
        checkpoint('latest.pt'); writer.close()
        atomic_json(output / 'exit.json', dict(iteration=iteration, samples=samples, signal_requested=stopping,
                    elapsed=previous_elapsed + time.monotonic() - began))
