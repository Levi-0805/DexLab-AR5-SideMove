"""Native V4 all-stage PPO; fixed-table, coverage-gated pose curricula."""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--parent', type=Path, required=True)
parser.add_argument('--train-domains', type=Path, required=True)
parser.add_argument('--development-domains', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--num-envs', type=int, default=4096)
parser.add_argument('--minibatch', type=int, default=8192)
parser.add_argument('--updates', type=int, default=6000)
parser.add_argument('--eval-every', type=int, default=100)
parser.add_argument('--resume', type=Path)
parser.add_argument('--seed', type=int, default=20261128)
AppLauncher.add_app_launcher_args(parser)
a = parser.parse_args()
app = AppLauncher(a)

try:
    import torch
    from ar5.tasks.side_move.joint import runner
    from ar5.tasks.side_move.joint.ppo import IndependentBundle, IndependentPPO
    from ar5.tasks.side_move.joint.curriculum import PushStarts
    from ar5.tasks.side_move.joint.state import joint_permutation, reorder_joints
    from ar5.tasks.side_move.robust.curriculum import DomainCurriculum
    from ar5.tasks.side_move.robust.progress import qualifies, observe, domain_ready
    from ar5.tasks.side_move.robust.workspace import next_level
    from ar5.tasks.side_move.robust.evaluation import evaluate_domain
    from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol
    from motor_identity_init import protect
    from align_lift_side_reward import install
    from brief import write_brief

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    install()
    a.output.mkdir(parents=True, exist_ok=True)
    resume_input=torch.load(a.resume,map_location='cpu',weights_only=False)if a.resume else None
    gentle_config=resume_input['manifest'].get('gentle_motion')if resume_input else None
    parent = torch.load(a.parent, map_location='cpu', weights_only=False)
    assert parent['manifest']['profile'] == 'Ultra'
    assert parent['manifest']['observation_dim'] == 165
    cfg = dict(parent['manifest']['config'])
    cfg.update(lab_root='.migration-cache/dexgym-lab', num_envs=a.num_envs,
               minibatch=a.minibatch, updates=a.updates, epochs=3,
               actor_lr_by_stage=[5e-6, 3e-6, 3e-6, 3e-6],
               min_actor_lr_by_stage=[1e-8]*4, target_kl=.02)
    payload, receipt = runner.load_banks(ROOT/cfg['bank_path'])
    env, payload, _ = runner.setup_environment(cfg, payload, a.num_envs, a.device)
    assert env.base.lab.implicit and env.base.physics_dt == .005
    for name, digest in payload['physics_sha256'].items():
        assert sha(ROOT/name) == digest, ('Qualification physics changed', name)
    push_path = ROOT/cfg['push_starts_path']
    starts = torch.load(push_path, map_location='cpu', weights_only=False)
    assert starts['physics_validated'] and starts['urdf_sha256'] == payload['urdf_sha256']
    if tuple(starts['joint_names']) != tuple(payload['joint_names']):
        order = joint_permutation(starts['joint_names'], payload['joint_names'])
        starts = dict(starts, states=reorder_joints(starts['states'], order))
    env.push_starts = PushStarts(starts, .4, receipt['bank_sha256'])
    replay_path=ROOT/'artifacts/robust_v4/parent-replay.pt'
    replay=torch.load(replay_path,map_location='cpu',weights_only=False)
    assert replay['joint_names']==payload['joint_names']
    assert replay['parent_policy_sha256']==sha(a.parent)
    assert replay['holding_bank_sha256']==parent['manifest']['holding_bank_input_sha256']
    assert len(replay['actual_insert'])==parent['manifest']['actual_Insert_endpoints']
    install_parent_protocol(env,replay)
    if gentle_config:
        from ar5.tasks.side_move.robust.gentle import install as install_gentle
        install_gentle(env,gentle_config)
    model = IndependentBundle(165, env.ready, env.scale, env.initial_std, a.seed).to(a.device)
    model.load_state_dict(parent['model'])
    handles = [h for k in (2, 3) for h in protect(model.policies[k])]
    ppo = IndependentPPO(model, cfg)

    def load_domains(path, split):
        data = torch.load(path/'starts.pt', map_location='cpu', weights_only=False)
        report = data['report']
        assert report['split'] == split
        assert report['physics_hz'] == 200 and report['object_writes_after_restore'] == 0
        assert report['model_sha256'] == env.base.lab.fingerprints()
        assert report['joint_names'] == payload['joint_names']
        assert report['source_bank_sha256'] == receipt['bank_sha256']
        assert report['parent_sha256'] == sha(a.parent)
        for name,digest in report['qualification_sha256'].items():
            assert sha(ROOT/name)==digest,('Qualification controller changed',name)
        return {k: dict(states=data['states'][torch.tensor([m['level'] == k for m in data['metadata']], dtype=torch.bool)],
                        proposals=data['proposals'][torch.tensor([m['level'] == k for m in data['metadata']], dtype=torch.bool)],canonical=data['canonical'],
                        metadata=[m for m in data['metadata'] if m['level'] == k], report=report)
                for k in map(int,report['counts'])}

    domains = load_domains(a.train_domains, 'train')
    development = load_domains(a.development_domains, 'development')
    curriculum = DomainCurriculum(env, domains, seed=a.seed)
    source = [*(ROOT/'ar5').rglob('*.py'),
              *Path(__file__).parent.glob('*.py')]
    source_hashes={str(path.relative_to(ROOT)):sha(path)for path in source}
    baseline=a.output/'parent-old-domain.json'
    if resume_input is not None and baseline.exists():
        assert resume_input['manifest']['parent_sha256']==sha(a.parent)
        assert resume_input['manifest']['source_sha256']==source_hashes
        parent_old=json.loads(baseline.read_text())
        assert parent_old['seed']==a.seed+30000 and parent_old['candidates']==min(256,a.num_envs)
        assert parent_old['success_rate']==resume_input['manifest']['old_domain_parent_rate']
    else:
        parent_old=evaluate_domain(env,model,payload,None,a.seed+30000)
        runner.atomic_json(baseline,parent_old)
    manifest = dict(version=4, name='Native fixed-table robust-pose curriculum',
                    parent_iteration=parent.get('iteration'), parent_sha256=sha(a.parent),
                    config=cfg, trained_stages=[0, 1, 2, 3], observations=165, actions=26,
                    physics_hz=200, control_hz=50, gravity_compensation='arm only',
                    physical_success_gates_unchanged=True,
                    pregrasp_training='measured qualified starts; home approach remains a separate validation gate',
                    train_domain_report=domains[1]['report'],
                    development_domain_report=development[1]['report'],
                    old_domain_parent_rate=parent_old['success_rate'], push_sha256=sha(push_path),
                    parent_replay_sha256=sha(replay_path),parent_actual_insert_count=len(replay['actual_insert']),
                    parent_holding_count=len(replay['holding']),contact_noise_minimum=.3,
                    domain_sha256={key: sha(path/'starts.pt') for key, path in
                                   [('train', a.train_domains), ('development', a.development_domains)]},
                    source_sha256=source_hashes,runtime_seed=a.seed,
                    fresh_optimizers=True, resume_physics_episodes_reset=True, gentle_motion=gentle_config)
    start, streak, saved, samples = 0, 0, None, 0
    progress_history = {}
    if a.resume:
        saved = resume_input
        for key in ('parent_sha256', 'domain_sha256', 'source_sha256', 'push_sha256','parent_replay_sha256','runtime_seed'):
            assert saved['manifest'][key] == manifest[key], ('Resume identity changed', key)
        model.load_state_dict(saved['model'])
        ppo.load_state_dict(saved['ppo'])
        curriculum.load_state_dict(saved['curriculum'])
        env.banks.load_state_dict(saved['bank'])
        start, streak = saved['iteration'], saved.get('promotion_streak', 0)
        samples = saved['samples']
        progress_history = saved.get('progress_history', {})
    runner.atomic_json(a.output/'manifest.json', manifest)
    obs = env.reset(None if saved else a.seed)
    # Apply the user's new rule to the most recent completed development check.
    # This only changes future resets; model/Adam/replay remain the resumed values.
    if saved and (a.output/'promotion.json').exists():
        prior=json.loads((a.output/'promotion.json').read_text())
        target=next_level(curriculum.level,domains)
        if prior['level']==curriculum.level and not prior.get('rolled_back') and target is not None:
            coverage=domains[target]['report']['counts'][str(target)]
            if qualifies(prior['chain_rate'],prior['old_drop'],prior['coverage']) and domain_ready(domains[target],target):
                curriculum.level=target;streak=0;obs=env.reset()
                runner.atomic_json(a.output/'resume-promotion.json',dict(iteration=start,from_level=prior['level'],next_level=target,rule='single full-chain development rate >90%',evidence_iteration=prior['iteration']))
    progress_history.setdefault(str(curriculum.level),dict(entered_at=start,best_rate=-1.,best_at=start,reviewed_at=start,reviews=0))
    if saved:
        torch.set_rng_state(saved['rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))

    def checkpoint(iteration):
        return dict(iteration=iteration, samples=samples, model=model.state_dict(), ppo=ppo.state_dict(),
                    curriculum=curriculum.state_dict(), bank=env.banks.state_dict(),
                    promotion_streak=streak, progress_history=progress_history, manifest=manifest,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())

    runner.save(a.output/'resumed.pt' if saved else a.output/'initial.pt', checkpoint(start))
    safety = a.output/'regression-safe.pt'
    if not saved:
        runner.save(safety, dict(model=model.state_dict(), ppo=ppo.state_dict(), iteration=start))
    elif not safety.exists():
        raise ValueError('Resume requires the associated regression-safe.pt checkpoint')
    gentle_baseline=a.output/(gentle_config.get('baseline_name','gentle-motion-baseline.json')if gentle_config else 'gentle-motion-baseline.json')
    if gentle_config and not gentle_baseline.exists():
        # Baseline the exact resumed policy before its first new-objective update.
        env.gentle_strength=0.
        measured=evaluate_domain(env,model,payload,development[curriculum.level],a.seed+30000+curriculum.level,from_home=True)
        reference=gentle_config.get('reference_success_rate',measured['success_rate'])
        if gentle_config.get('version',1)>=2 and measured['success_rate']<reference-.05 and gentle_config.get('push_slew_rad_s')is not None:
            runner.atomic_json(a.output/'push-control-rejected-baseline.json',dict(iteration=start,report=measured,reference_success_rate=reference,requested_profile=dict(gentle_config)))
            # Keep the push-only reward change if the controller fails its
            # pre-update server regression check. Never silently accept a
            # lower baseline merely because it is the new controller.
            gentle_config['push_slew_rad_s']=None
            gentle_config['control_fallback_reason']='Baseline full-chain success dropped over five percentage points'
            env.gentle_motion['push_slew_rad_s']=None
            measured=evaluate_domain(env,model,payload,development[curriculum.level],a.seed+30000+curriculum.level,from_home=True)
        gentle_config['anchor_level']=curriculum.level
        gentle_config['anchor_success_rate']=max(reference,measured['success_rate'])
        runner.atomic_json(gentle_baseline,dict(iteration=start,level=curriculum.level,report=measured,objective=gentle_config))
        obs=env.observation()
    began = time.time()
    iteration = start
    for iteration in range(start+1, a.updates+1):
        tick = time.time()
        if gentle_config:
            env.gentle_strength=gentle_config.get('weight_scale',1.)*min(1.,max(0.,(iteration-gentle_config['start_iteration'])/gentle_config['ramp_updates']))
        obs, batch, terms, info, error = runner.collect(env, model, ppo, obs, 64)
        stats = ppo.update(batch)
        if iteration==start+1 and a.num_envs>=128:
            assert set(stats)=={0,1,2,3},'All four stages must receive actual PPO updates'
        samples += a.num_envs*64
        events = curriculum.events
        stages = {str(k): dict(samples=stats.get(k, {}).get('samples', 0),
                              episodes=sum(e['stage'] == k for e in events),
                              successes=sum(e['stage'] == k and e['success'] for e in events))
                  for k in range(4)}
        record = dict(iteration=iteration, level=curriculum.level, seconds=time.time()-tick,
                      elapsed=time.time()-began, samples=samples, stats=stats,
                      stages=stages, critic_storage_max_error=error,
                      predecessor_counts={str(k): len(v) for k, v in curriculum.buffers.items()},
                      push_curriculum_counts={str(k):len(v)for k,v in curriculum.push_buffers.items()},
                      push_curriculum_mixed=curriculum.push_mixed,push_curriculum_eligible=curriculum.push_eligible,
                      gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20)
        if gentle_config:
            record['gentle_motion']=dict(strength=env.gentle_strength,start_iteration=gentle_config['start_iteration'],
                version=gentle_config.get('version',1),push_slew_rad_s=gentle_config.get('push_slew_rad_s'),active_stages=gentle_config.get('active_stages',[0,1,2,3]),
                mean_penalty_by_stage={str(k):float(torch.stack(v).sum(0)[0]/torch.stack(v).sum(0)[2])for(k,name),v in terms.items()if name=='gentle_total'})
        runner.atomic_json(a.output/'status.json', record)
        with (a.output/'metrics.jsonl').open('a') as log:
            log.write(json.dumps(record)+'\n')
        env.completed.clear()
        curriculum.events.clear()
        if iteration == 1 or iteration % 10 == 0:
            print('V4_PPO', iteration, 'level', curriculum.level, 'seconds', round(record['seconds'], 2), flush=True)
        if iteration % a.eval_every == 0:
            if iteration % 500 == 0:
                runner.save(a.output/f'evaluated-{iteration}.pt', checkpoint(iteration))
            level = curriculum.level
            report = evaluate_domain(env, model, payload, development[level], a.seed+30000+level,from_home=True)
            old = evaluate_domain(env, model, payload, None, a.seed+30000)
            runner.atomic_json(a.output/f'chain-{iteration}.json', report)
            runner.atomic_json(a.output/f'old-domain-{iteration}.json', old)
            obs = env.observation()
            count = domains[level]['report']['counts'][str(level)]
            coverage = count['accepted']/count['proposed']
            worst = min(row['rate'] for row in report['bins'].values() if row['candidates'])
            old_drop = parent_old['success_rate']-old['success_rate']
            ok = qualifies(report['success_rate'], old_drop, coverage)
            streak = streak+1 if ok else 0
            promotion = dict(iteration=iteration, level=level, coverage=coverage,
                             chain_rate=report['success_rate'], worst_bin=worst,
                             old_drop=old_drop, streak=streak, rolled_back=False,
                             rule='single >90%; stagnation review after 500 updates without a new best')
            review=observe(progress_history,level,iteration,report)
            if review:
                if review['reset_stage_weights'] is not None:
                    curriculum.stage_weights[str(level)]=review['reset_stage_weights']
                runner.atomic_json(a.output/f'stagnation-review-{iteration}.json',review)
                promotion['stagnation_review']=review
            gentle_drop=(gentle_config['anchor_success_rate']-report['success_rate']
                         if gentle_config and level==gentle_config['anchor_level'] else 0.)
            gentle_old_drop=(gentle_config.get('reference_old_success_rate',parent_old['success_rate'])-old['success_rate']if gentle_config else 0.)
            if gentle_config:
                promotion['gentle_anchor_drop']=gentle_drop
                promotion['gentle_old_domain_drop']=gentle_old_drop
            if old_drop > .05 or gentle_drop > .05 or gentle_old_drop > .05:
                if gentle_config and (gentle_drop > .05 or gentle_old_drop > .05):
                    gentle_config['weight_scale']=gentle_config.get('weight_scale',1.)*.5
                    promotion['gentle_weight_scale']=gentle_config['weight_scale']
                safe = torch.load(safety, map_location='cpu', weights_only=False)
                model.load_state_dict(safe['model'])
                ppo.load_state_dict(safe['ppo'])
                for opt in ppo.actor_opts:
                    for group in opt.param_groups:
                        group['lr'] = max(1e-8, group['lr']*.5)
                streak = 0
                promotion.update(rolled_back=True, restored_from=safe['iteration'])
                obs = env.reset()
            else:
                runner.save(safety, dict(model=model.state_dict(), ppo=ppo.state_dict(), iteration=iteration))
            target=next_level(level,domains)
            if ok and not promotion['rolled_back'] and target is not None:
                next_count = domains[target]['report']['counts'][str(target)]
                if domain_ready(domains[target],target):
                    curriculum.level = target
                    streak = 0
                    progress_history.setdefault(str(target),dict(entered_at=iteration,best_rate=-1.,best_at=iteration,reviewed_at=iteration,reviews=0))
                    obs = env.reset()
                else:
                    promotion['blocked_next_level']=dict(level=target,reason='initialization coverage cannot exceed the 90% full-domain goal',coverage=next_count['accepted']/next_count['proposed'])
            promotion['next_level'] = curriculum.level
            runner.atomic_json(a.output/'promotion.json', promotion)
            runner.atomic_json(a.output/'progress-history.json',progress_history)
            if iteration % 500 == 0:
                runner.save(a.output/f'model-{iteration}.pt', checkpoint(iteration))
                runner.atomic_json(a.output/f'brief-{iteration}.json',
                                   dict(version=4, iteration=iteration, level=level, new_domain=report,
                                        old_domain=old, promotion=promotion,
                                        evaluated_model=f'evaluated-{iteration}.pt',continuation_model=f'model-{iteration}.pt',
                                        scope='development selection; independent final test pending'))
                write_brief(a.output/f'brief-{iteration}.md',iteration,report,old,promotion)
        if iteration % 50 == 0 or stop[0]:
            runner.save(a.output/'latest.pt', checkpoint(iteration))
        if stop[0]:
            break
    runner.save(a.output/'latest.pt', checkpoint(iteration))
    runner.atomic_json(a.output/'exit.json', dict(iteration=iteration, signal_requested=stop[0]))
except BaseException:
    import traceback
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'error.txt').write_text(traceback.format_exc())
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
