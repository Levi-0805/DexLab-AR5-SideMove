"""Native joint training with private PPO state and auditable bank provenance."""
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import torch
from ar5 import ROOT
from ar5.robot_profile import LAB, NAME
from ..audit import audit_values
from .bank import ResetBank
from .env import JointEnv
from .ppo import IndependentBundle,IndependentPPO,gae
from .state import capture,STAGE_NAMES
from . import holding
from .migration import fork_three


def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def save(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def qualification_source_digest(name, source):
    """Verify frozen physics while allowing only two audited readback edits.

    Original banks remain unchanged. Canonicalizing these exact expressions
    preserves verification of every physics, control and success-gate byte.
    See reports/torque-contact-reader-fix.json in the research workspace.
    """
    replacements = {'ar5/tasks/side_move/stage1_probe/scene.py': ('    # Preserve all reported contacts, including larger contact manifolds.\n    # This only expands the readback tensor, not PhysX or sensor capacity.\n    width = max(16, int(count.max().item())) if count.numel() else 16', "    width = 16\n    if (count > width).any():\n        raise RuntimeError('More than 16 contact points in one body/filter pair; increase gather width')"), 'ar5/tasks/side_move/stage1_probe/env.py': ('reshape(self.num_envs,4,3,upward.shape[-1])', 'reshape(self.num_envs,4,3,16)')}
    if name in replacements:
        revised, original = replacements[name]
        if revised in source:
            if source.count(revised) != 1:
                raise ValueError('Ambiguous contact readback compatibility edit')
            source = source.replace(revised, original)
    return hashlib.sha256(source.encode()).hexdigest()


def load_banks(path):
    path=Path(path);receipt=json.loads(path.with_suffix('.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt['bank_sha256']:raise ValueError('Bank checksum mismatch')
    p=torch.load(path,map_location='cpu',weights_only=False)
    if LAB:
        if (p.get('recipe')!='sidemove-lab-torque-v1' or p.get('robot_profile')!=NAME
                or not p.get('validated') or p['seeds'].shape[1]<128):
            raise ValueError('Lab training requires independently qualified new-model reset banks')
        from ar5.lab_model import ASSET
        if p['source_manifest'] != json.loads((ASSET/'source_manifest.json').read_text()):
            raise ValueError('Reset bank model provenance differs')
        for name,digest in p['source_manifest']['files'].items():
            if hashlib.sha256((ASSET/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Pinned model input changed: {name}')
        for name,digest in p['physics_sha256'].items():
            if qualification_source_digest(name, (ROOT/name).read_text())!=digest:
                raise ValueError(f'Reset qualification physics changed: {name}')
        if p['holdout'].shape[0]!=4 or p['holdout'].shape[-1]!=172 or not torch.isfinite(p['holdout']).all():
            raise ValueError('Incomplete lab holdout states')
        return p,receipt
    if p['recipe'] not in ('sidemove-joint-lhtb-v1','sidemove-joint-sidehold-v2') or not p['validated'] or p['seeds'].shape[1]<8192:
        raise ValueError('Four qualified banks of at least 8192 states required')
    if p['recipe']=='sidemove-joint-lhtb-v1' and p['provenance']['stage4_success']!='Original strict bilateral palm gate, fixed 3 seconds':
        raise ValueError('Stage4 palm requirement changed')
    if p['recipe']=='sidemove-joint-sidehold-v2' and len(p.get('holding_ready',[]))!=26:
        raise ValueError('A measured Stage3 holding motor target is required')
    return p,receipt


def collect(env,bundle,ppo,obs,horizon):
    keys=('obs','action','logp','value','mean','sigma','factor','raw_reward','reward','boundary')
    records={key:[] for key in keys};terms={}
    factor=env.noise_factor()
    for _ in range(horizon):
        action,lp,value,mean,sigma=bundle.act(obs,factor)
        stage=obs[:,-4:].argmax(-1)
        next_obs,reward,boundary,info=env.step(action,with_noise_factor=True)
        scaled=(reward/ppo.reward_second[stage].sqrt().clamp_min(.5)).clamp(-80,80)
        values=(obs,action,lp,value,mean,sigma,factor,reward,scaled,boundary)
        for key,v in zip(keys,values):records[key].append(v.detach())
        for k,group in info['terms'].items():
            for name,stats in group.items():terms.setdefault((k,name),[]).append(stats)
        obs=next_obs
        factor=info['next_noise_factor']
    data={key:torch.stack(v) for key,v in records.items()}
    with torch.no_grad():
        advantage,returns=gae(data['reward'],data['value'],data['boundary'],bundle.value(obs))
    data['advantage']=advantage;data['returns']=returns
    # Re-evaluate the stored pre-action critic, before any network/norm update.
    flat=data['obs'].flatten(0,1);value=data['value'].flatten()
    ix=torch.linspace(0,len(flat)-1,min(256,len(flat)),device=flat.device).long()
    with torch.no_grad():
        scale=max(float(p.value_scale) for p in bundle.policies)
        error=audit_values(value[ix],bundle.value(flat[ix]),value.new_tensor(scale))
    return obs,{key:v.flatten(0,1) for key,v in data.items()},terms,info,error


def check(env,bundle,ppo,payload,output):
    obs=env.reset(env.seed)
    ids=torch.arange(env.num_envs,device=env.device)
    before=capture(env.base,ids)
    env.enter(ids,(env.stage+1)%4)
    assert torch.equal(before,capture(env.base,ids)),'Handoff overwrote physical state'
    env.reset(env.seed)
    untouched=capture(env.base,ids[1:]);env.reset(ids=ids[:1])
    assert torch.equal(untouched,capture(env.base,ids[1:])),'Partial reset changed unrelated scene'
    obs=env.observation()
    for k,p in enumerate(bundle.policies):
        selected=obs[obs[:,-4:].argmax(-1)==k]
        p.norm.update(selected[:,:-4])
    obs,batch,terms,info,error=collect(env,bundle,ppo,obs,8)
    assert torch.isfinite(obs).all() and torch.isfinite(batch['raw_reward']).all()
    stats=ppo.update(batch)
    assert len(stats)==4,'One stage received no smoke-update samples'
    for k in range(4):
        p=bundle.policies[k];sub=batch['obs'][batch['obs'][:,-4:].argmax(-1)==k][:8]
        with torch.no_grad():expected=p.actor(p.norm(sub))
        from .ppo import PrivatePolicy
        standalone=PrivatePolicy(env.observation_dim,env.ready[k]/env.scale[k],env.initial_std[k]).to(env.device)
        standalone.load_state_dict(p.state_dict())
        with torch.no_grad():actual=standalone.actor(standalone.norm(sub))
        torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    result=dict(finite=True,observation_dim=env.observation_dim,actions=26,onehot=4,
        private_actor_critic_pairs=4,independent_adam_optimizers=8,handoff_physics_unchanged=True,
        partial_reset_isolated=True,critic_storage_max_error=error,standalone_export_exact=True,
        strict_stage4_palms=not env.side_hold,holding_contract=holding.CONTRACT if env.side_hold else None,
        actual_ppo_updates=stats,gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20)
    if LAB:
        import xml.etree.ElementTree as ET
        from ar5.lab_model import URDF
        expected={link.get('name'):float(link.find('inertial/mass').get('value'))
            for link in ET.parse(URDF).findall('link')
            if '_arm_link' in link.get('name') or '_hand_' in link.get('name')}
        robot=env.base.robot
        body_ids=[robot.body_names.index(name) for name in expected]
        actual=robot.root_physx_view.get_masses()[:,body_ids].cpu()
        nominal=torch.tensor(list(expected.values()))
        mass_error=float((actual-nominal).abs().max())
        assert mass_error<1e-5 and len(expected)==50, 'Imported moving-body masses differ from URDF'
        assert not any(name.endswith('_flange_frame') for name in robot.body_names), 'Spurious tool-frame body'
        result['model_mass_check']=dict(moving_bodies=50,max_error_kg=mass_error,
            moving_mass_per_arm_kg={side:sum(v for n,v in expected.items() if n.startswith(side+'_')) for side in 'LR'})
        from .evaluation import evaluate
        limits=env.max_steps.clone()
        try:
            env.max_steps.fill_(4)
            short,_=evaluate(env,bundle,payload,env.seed+100000)
        finally:
            env.max_steps.copy_(limits)
        result['evaluation_restore_smoke']=dict(controls=4,
            object_write_attempts=short['object_write_attempts'],
            max_state_error=short['training_state_restore_max_error'],
            note='Four-step integration check, not a task-success evaluation')
    atomic_json(output/'check.json',result);print('JOINT CHECK',json.dumps(result),flush=True)


def run(args,cfg):
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    n=args.num_envs or cfg['num_envs'];payload,receipt=load_banks(ROOT/cfg['bank_path'])
    bank=ResetBank(payload['seeds'],payload['groups'],seed=cfg['seed'])
    if cfg['recipe']!=payload['recipe']:raise ValueError('Training recipe and reset bank differ')
    env=JointEnv(n,args.device,cfg['seed'],bank,holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
    if env.base.robot.joint_names!=payload['joint_names']:raise ValueError('Robot joint order differs from seed states')
    bundle=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
    curriculum_hash=None
    if cfg.get('push_start_fraction') and args.mode!='evaluate':
        from .curriculum import PushStarts
        if not args.push_starts: raise ValueError('Supply --push-starts for the curriculum configuration')
        curriculum_hash=hashlib.sha256(args.push_starts.read_bytes()).hexdigest()
        receipt_path=args.push_starts.with_suffix('.json')
        if json.loads(receipt_path.read_text())['sha256']!=curriculum_hash: raise ValueError('Push bank checksum mismatch')
        env.push_starts=PushStarts(torch.load(args.push_starts,map_location='cpu',weights_only=False),
                                   cfg['push_start_fraction'],receipt['bank_sha256'])
    ppo=IndependentPPO(bundle,cfg)
    source=sorted((ROOT/'ar5').rglob('*.py'))+[ROOT/'scripts/side_move/joint.py',ROOT/'assets/AR5/joint_config.json',ROOT/'configs/SidePivotKinematics.json']
    if LAB:
        from ar5.lab_model import ASSET
        source += [ROOT/'configs/SideMoveLabReady.json',ASSET/'source_manifest.json',ASSET/'generated/robot.urdf']
        source += [p for p in (ASSET/'generated').rglob('*') if p.suffix in ('.usd','.usda','.usdc') and 'bare' not in p.parts]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source}
    manifest=dict(recipe=cfg['recipe'],config=cfg,source_sha256=hashes,bank_sha256=receipt['bank_sha256'],
        num_envs=n,observation_dim=env.observation_dim,actions=26,stage_names=STAGE_NAMES,
        actor_hidden=[512,256,128],critic_hidden=[512,256,128],private_policies=4,adam_optimizers=8,
        onehot_in_actor_and_critic=True,push_starts_sha256=curriculum_hash,
        robot_profile=NAME,physics_hz=round(1/env.base.physics_dt),control_hz=50,
        action_mapping='clamp(action * per-stage scale, native joint limits), absolute from robot zero',
        ready=env.ready.tolist(),action_scale=env.scale.tolist(),initial_std_rad=(env.initial_std*env.scale).tolist(),
        strict_stage4_palms=not env.side_hold,holding_contract=holding.CONTRACT if env.side_hold else None,
        holding_seconds=[.3,.3,.5,3.],gpu=torch.cuda.get_device_name(),
        seed_states_only_from_probes=not env.side_hold,pretrained_weights_loaded=False,imitation=False)
    if LAB:
        from ar5.lab_model import PD_PROFILE, ARM_NAMES
        from ar5.lab_control import LAG_LIMIT, SERVO_DT, POLICY_DT
        manifest.update(reset_state_provenance='New-model IK proposals physically qualified; no inherited success labels',
            gravity_compensation='bare arm links only; hand and flange uncompensated',
            friction_model='ideal zero net joint-friction residual after firmware compensation',
            servo='explicit fitted-model PD, limited reference, user/total torque caps, torque slew',
            model_commit=payload['source_manifest']['commit'],
            servo_contract=dict(pd_profile=PD_PROFILE,arm_order=ARM_NAMES,
                kp=env.base.servo.kp.tolist(),kd=env.base.servo.kd.tolist(),
                torque_cap_nm=env.base.servo.cap.tolist(),torque_slew_nm_s=env.base.servo.slew.tolist(),
                reference_speed_rad_s=env.base.servo.speed.tolist(),tracking_lag_rad=LAG_LIMIT,
                servo_dt=SERVO_DT,policy_dt=POLICY_DT,hardware_command='tau_user only'))
    fork=getattr(args,'fork_from',None);migration=None
    if fork:
        if not env.side_hold:raise ValueError('The new Stage4 fork requires the side-hold recipe')
        parent=torch.load(fork,map_location=env.device,weights_only=False)
        migration=fork_three(bundle,ppo,bank,parent,env.scale)
        migration.update(parent_path=str(fork),parent_sha256=hashlib.sha256(Path(fork).read_bytes()).hexdigest())
        manifest.update(pretrained_weights_loaded=True,transferred_stages=[1,2,3],fresh_stages=[4],migration=migration,
                        seed_states_only_from_probes=False)
        atomic_json(args.output/'migration.json',migration)
    atomic_json(args.output/'manifest.json',manifest)
    if args.mode=='check':check(env,bundle,ppo,payload,args.output);return
    iteration=samples=0
    if args.checkpoint:
        saved=torch.load(args.checkpoint,map_location=env.device,weights_only=False)
        if saved['manifest']['recipe']!=cfg['recipe'] or saved['manifest']['bank_sha256']!=receipt['bank_sha256']:
            raise ValueError('Checkpoint recipe/bank differs')
        if args.mode=='train' and saved['manifest']['source_sha256']!=hashes:raise ValueError('Changed source requires a fresh learner')
        old=saved['manifest']
        if args.mode=='train' and (old.get('push_starts_sha256')!=curriculum_hash or
                old['config'].get('push_start_fraction',0)!=cfg.get('push_start_fraction',0)):
            raise ValueError('Resume requires the same curriculum and actor inputs')
        bundle.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo'])
        iteration=saved['iteration'];samples=saved['samples']
        migration=saved['manifest'].get('migration')
        if migration:
            manifest.update(migration=migration,pretrained_weights_loaded=True,transferred_stages=[1,2,3],fresh_stages=[4])
            atomic_json(args.output/'manifest.json',manifest)
        if args.mode=='train':
            bank.load_state_dict(saved['bank']);torch.set_rng_state(saved['rng'].cpu())
            torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
    if args.mode=='evaluate':
        if not args.checkpoint:raise ValueError('Evaluation requires a trained joint bundle')
        from .evaluation import evaluate
        skill,_=evaluate(env,bundle,payload,cfg['seed']+100000)
        chain,_=evaluate(env,bundle,payload,cfg['seed']+200000,chain=True)
        atomic_json(args.output/'evaluation.json',dict(skills=skill,full_chain=chain));print('JOINT EVAL',json.dumps(dict(skills=skill,full_chain=chain)),flush=True);return
    (args.output/'exit.json').unlink(missing_ok=True)
    obs=env.reset(None if args.checkpoint else cfg['seed'])
    if not args.checkpoint:
        for k,p in enumerate(bundle.policies):
            if not fork or k==3:p.norm.update(obs[obs[:,-4:].argmax(-1)==k,:-4])
    stopping=False
    def stop(*unused):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def checkpoint(name):
        save(args.output/name,dict(model=bundle.state_dict(),ppo=ppo.state_dict(),bank=bank.state_dict(),
            iteration=iteration,samples=samples,manifest=manifest,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    checkpoint('initial.pt' if not args.checkpoint else 'resumed.pt')
    atomic_json(args.output/'fresh-start-proof.json',dict(checkpoint=str(args.checkpoint) if args.checkpoint else None,
        iteration=iteration,samples=samples,actor_optimizer_states=[len(o.state) for o in ppo.actor_opts],
        critic_optimizer_states=[len(o.state) for o in ppo.critic_opts],random_actor_and_critic=not bool(args.checkpoint or fork),
        migration=migration,random_stages=[4] if fork else [1,2,3,4] if not args.checkpoint else [],
        copied_probe_weights=False,initial_private_model_sha256=[hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in p.state_dict().values())).hexdigest() for p in bundle.policies]))
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(args.output/'tensorboard'));began=time.time();recent=[];best=(-1.,-1.,-1.)
    if args.checkpoint and (args.output/'best.json').exists():
        from .evaluation import score
        best=score(json.loads((args.output/'best.json').read_text()))
    try:
        while iteration<(args.updates or cfg['updates']) and not stopping:
            start=time.time();obs,batch,terms,info,error=collect(env,bundle,ppo,obs,cfg['horizon'])
            stats=ppo.update(batch);iteration+=1;samples+=n*cfg['horizon']
            for row in env.completed:
                recent.extend(zip(row['stage'].tolist(),row['success'].tolist(),row['source'].tolist(),row['group'].tolist()))
            env.completed.clear();recent=recent[-32768:]
            stage=batch['obs'][:,-4:].argmax(-1)
            groups={}
            for k in range(4):
                raw=batch['raw_reward'][stage==k];episodes=[v for v in recent if v[0]==k]
                groups[k]=dict(name=STAGE_NAMES[k],**stats.get(k,{}),reward_mean=float(raw.mean()) if len(raw) else 0.,
                    reward_std=float(raw.std(unbiased=False)) if len(raw) else 0.,
                    rolling_episodes=len(episodes),rolling_success=sum(v[1] for v in episodes)/max(1,len(episodes)),
                    rollout_fraction=float((stage==k).float().mean()))
                cohorts={}
                for label,source,family in [('seed_generated',0,0),('seed_predecessor',0,1),
                                           ('online_predecessor_bank',1,1),('physical_handoff',-1,1),
                                           ('left_contact',-2,0),('approach_edge',-2,1),('receiver_support',-2,2)]:
                    part=[v for v in episodes if v[2]==source and v[3]==family]
                    cohorts[label]=dict(episodes=len(part),successes=sum(v[1] for v in part),
                                        success_rate=sum(v[1] for v in part)/len(part) if part else None)
                groups[k]['cohorts']=cohorts
            terms_out={}
            for (k,name),values in terms.items():
                z=torch.stack(values);count=z[:,2].sum();mean=z[:,0].sum()/count
                std=(z[:,1].sum()/count-mean.square()).clamp_min(0.).sqrt()
                terms_out.setdefault(k,{})[name]=dict(mean=float(mean),std=float(std))
            record=dict(iteration=iteration,samples=samples,seconds=time.time()-start,elapsed=time.time()-began,
                stages=groups,bank=bank.stats(),reward_terms=terms_out,critic_storage_max_error=error,
                full_chain_training_attempts=env.chain_attempts,full_chain_training_successes=env.chain_successes,
                gpu_allocated_mb=torch.cuda.memory_allocated()/2**20,gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20)
            atomic_json(args.output/'status.json',record)
            with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            for k,row in groups.items():
                for name,value in row.items():
                    if isinstance(value,(int,float)):writer.add_scalar(f'stage{k+1}/{name}',value,iteration)
                for cohort,values in row['cohorts'].items():
                    if values['success_rate'] is not None:
                        writer.add_scalar(f'stage{k+1}/success_by_start/{cohort}',values['success_rate'],iteration)
            if iteration==1 or iteration%10==0:
                print('JOINT',iteration,'success',[round(groups[k]['rolling_success'],3) for k in range(4)],
                    'occupancy',[round(groups[k]['rollout_fraction'],3) for k in range(4)],'sec',round(record['seconds'],2),flush=True)
            if iteration%cfg['save_every']==0:
                checkpoint('latest.pt');checkpoint(f'model-{iteration}.pt')
                for old in sorted(args.output.glob('model-*.pt'),key=lambda p:int(p.stem.split('-')[-1]))[:-2]:old.unlink()
                for k,p in enumerate(bundle.policies):
                    target=args.output/'skills'/f'stage{k+1}';target.mkdir(parents=True,exist_ok=True)
                    save(target/'policy.pt',dict(model=p.state_dict(),stage=k,iteration=iteration,recipe=cfg['recipe'],
                        observation_dim=env.observation_dim,ready=env.ready[k],scale=env.scale[k],initial_std=env.initial_std[k],noise_ceiling_factor=p.noise_ceiling_factor,
                        robot_profile=NAME,servo_contract=manifest.get('servo_contract')))
            due=cfg['eval_every'] and iteration%cfg['eval_every']==0
            external=cfg.get('external_evaluation',False)
            if external and (due or iteration==1):
                queue=args.output/'evaluation-queue'
                queue.mkdir(exist_ok=True)
                save(queue/f'policy-{iteration}.pt',dict(model=bundle.state_dict(),iteration=iteration,
                     samples=samples,elapsed=record['elapsed'],manifest=manifest))
            if due and not external:
                from .evaluation import evaluate,score
                report,obs=evaluate(env,bundle,payload,cfg['seed']+100000)
                for k,row in report['stages'].items():
                    writer.add_scalar(f'evaluation/stage{k+1}/deterministic',row['successes']/row['candidates'],iteration)
                if cfg.get('eval_stochastic',False):
                    noisy,obs=evaluate(env,bundle,payload,cfg['seed']+100000,stochastic=True)
                    atomic_json(args.output/f'eval-noisy-{iteration}.json',noisy)
                    for k,row in noisy['stages'].items():
                        writer.add_scalar(f'evaluation/stage{k+1}/training_noise',row['successes']/row['candidates'],iteration)
                if iteration%cfg.get('chain_eval_every',cfg['eval_every']*5)==0:
                    chain,obs=evaluate(env,bundle,payload,cfg['seed']+200000,chain=True)
                    atomic_json(args.output/f'chain-{iteration}.json',chain)
                    writer.add_scalar('evaluation/full_chain/deterministic',chain['success_rate'],iteration)
                atomic_json(args.output/f'eval-{iteration}.json',report)
                ranking=score(report)
                if ranking>best:best=ranking;checkpoint('best.pt');atomic_json(args.output/'best.json',dict(iteration=iteration,**report))
                print('JOINT EVAL',iteration,json.dumps(report),flush=True)
            threshold = cfg.get('stop_chain_rate')
            marker = args.output/'first-chain-99.json'
            if external and threshold is not None and marker.is_file():
                measured = json.loads(marker.read_text())
                if (measured['bank_sha256'] == receipt['bank_sha256'] and measured['iteration'] <= iteration
                        and measured['candidates'] == 256 and measured['success_rate'] >= threshold):
                    print('Held-out chain target reached at snapshot', measured['iteration'], flush=True)
                    stopping = True
            minimum=cfg.get('min_free_gpu_gb',2.)
            if torch.cuda.mem_get_info()[0]<minimum*1024**3:
                stopping=True;print(f'Own joint learner stopping below {minimum} GiB free VRAM',flush=True)
    finally:
        checkpoint('latest.pt');writer.close()
        atomic_json(args.output/'exit.json',dict(iteration=iteration,samples=samples,signal_requested=stopping,elapsed=time.time()-began))
