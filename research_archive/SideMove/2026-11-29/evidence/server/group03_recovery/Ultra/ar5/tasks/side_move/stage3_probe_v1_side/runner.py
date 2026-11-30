"""V1 reproduction with only the bilateral side-support success condition corrected."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from ar5 import ROOT


def atomic_json(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(path)


def main(stage):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['validate','sweep','check','build-bank','train','evaluate'])
    p.add_argument('--num-envs',type=int,default=256)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',type=Path)
    p.add_argument('--bank-size',type=int,default=8192)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--horizon',type=int,default=64)
    p.add_argument('--minibatch',type=int,default=8192)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--episode-seconds',type=float,default=8.)
    p.add_argument('--arm-noise-mm',type=float,default=20. if stage==3 else 8.)
    p.add_argument('--seed',type=int,default=20261111 if stage==3 else 20261112)
    p.add_argument('--no-dr',action='store_true')
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args(); args.output=args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    app=AppLauncher(args); status=0
    try: run(args,stage)
    except BaseException as e:
        import traceback
        atomic_json(args.output/'error.json',dict(error=repr(e),traceback=traceback.format_exc()))
        traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


def run(args,stage):
    import numpy as np
    import torch
    from .env import Stage3Env as LiftEnv
    from . import logic
    from ..lift_probe.ppo import ActorCritic,PPO,collect_rollout,gae
    from ar5.tasks.side_move.audit import audit_values
    torch.set_num_threads(4); torch.manual_seed(args.seed);np.random.seed(args.seed)
    bank=None
    if args.bank:
        payload=torch.load(args.bank,map_location='cpu',weights_only=False)
        if payload.get('stage') != stage or payload.get('recipe') != 's3-v1' or not payload.get('validated'):
            raise ValueError('A physically validated bank for this exact stage is required')
        bank=payload['states']
    if args.mode=='train' and bank is None: raise ValueError('Build a validated lift/hold bank before training')
    env=LiftEnv(stage,args.num_envs,args.device,args.seed,bank,args.episode_seconds,not args.no_dr,args.arm_noise_mm)
    root=ROOT
    files=sorted((root/'ar5/tasks/side_move').rglob('*.py'))+[root/'scripts/side_move/stage3_probe_v1_side.py',root/f'configs/SideMoveStage{stage}Seeds.json',root/'configs/SidePivotKinematics.json',root/'assets/AR5/joint_config.json']
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=dict(task=f'SideMove/Stage{stage}Probe',recipe='s3-v1-side',algorithm='pure PPO, isolated skill, no demonstrations',
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},source_sha256=hashes,
        obs_dim=env.observation_dim,actions=26,actor_hidden=[512,256,128],critic_hidden=[512,256,128],
        onehot=[int(i==stage-1) for i in range(4)],physics_hz=300,policy_hz=50,action_mapping='clamp(action*scale,limits), zero offset',
        action_scale=env.scale.tolist(),initial_std_rad=(env.scale*env.initial_std).tolist(),ready=env.ready.tolist(),
        bank_count=0 if bank is None else len(bank['q']),bank_sha256=None if not args.bank else hashlib.sha256(args.bank.read_bytes()).hexdigest(),
        success_contact='each palm plus spatially classified thumb side-wall normal load > 1.5% weight',
        reset_family='original s3-v1 fixture-0 DR',dense_reward='unchanged s3-v1; only success terminal event differs',pid=os.getpid(),gpu=torch.cuda.get_device_name(),
        fixed_hold_seconds=logic.HOLD_SECONDS[stage],holding_curriculum=False,
        reward=dict(object_max=.070 if stage==3 else .055,grasp_max=.060,stable_max=.035 if stage==3 else .050,time=-.006,success=40.,failure=-3.,potential=False))
    atomic_json(args.output/'manifest.json',manifest)
    def save(path,data):
        tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
    if args.mode in ('validate','sweep'):
        from ..lift_probe.validation import validate
        receipt=validate(env,args.output,args.mode=='sweep')
        if args.mode=='validate' and (receipt['initial_passes'] < env.num_envs or receipt['physical_motion_passes'] < env.num_envs):
            raise RuntimeError('Physical lift/retention feasibility is not fully qualified')
        return
    if args.mode=='build-bank':
        if args.bank_size < 8192: raise ValueError('A probe bank must contain at least 8192 validated states')
        accepted=[]; count=attempted=0
        while count < args.bank_size:
            size=min(env.num_envs,args.bank_size-count); ids=torch.arange(size,device=env.device)
            env.restore(env.make_seeds(size,args.seed+attempted),ids)
            env.physics(150); env.set_reference(ids)
            state=env.state(); valid=logic.initial_gate(state,stage)[:size]
            passed=ids[valid]; accepted.append(env.capture(passed));count+=len(passed);attempted+=size
            atomic_json(args.output/'bank-progress.json',dict(validated=count,attempted=attempted,required=args.bank_size))
            print('BANK',count,'/',args.bank_size,'attempted',attempted,flush=True)
            if attempted > args.bank_size*8: raise RuntimeError('Lift/hold bank rejection budget exhausted')
        combined={k:torch.cat([v[k] for v in accepted])[:args.bank_size] for k in accepted[0]}
        save(args.output/f'stage{stage}-bank.pt',dict(stage=stage,recipe=f's{stage}-v1',validated=True,states=combined,count=count,attempted=attempted,manifest=manifest))
        atomic_json(args.output/'bank.json',dict(stage=stage,validated=True,count=count,attempted=attempted,settle_physics_steps=150,seed=args.seed))
        return
    model=ActorCritic(env.observation_dim,env.ready/env.scale,env.initial_std).to(env.device)
    if args.mode=='check':
        from ..lift_probe.validation import summary
        env.physics(150);env.set_reference();initial=env.state(); valid=logic.initial_gate(initial,stage)
        assert valid.all(),summary(initial)
        observation,tensors,info,_=collect_rollout(env,model,env.observation(),8)
        obs,_,_,values,*_=tensors
        with torch.no_grad(): error=audit_values(values.flatten(),model.value(obs.flatten(0,1)),model.value_scale)
        untouched=env.robot.data.joint_pos[1:].clone(); env.reset(ids=torch.tensor([0],device=env.device))
        assert torch.equal(untouched,env.robot.data.joint_pos[1:])
        assert torch.isfinite(observation).all() and torch.isfinite(tensors[4]).all()
        atomic_json(args.output/'check.json',dict(initial_valid=int(valid.sum()),count=env.num_envs,partial_reset_isolated=True,
            critic_storage_max_error=error,obs_dim=env.observation_dim,onehot=[int(i==stage-1) for i in range(4)],finite=True))
        print('CHECK PASS',flush=True);return
    ppo=PPO(model,args.minibatch,args.epochs)
    iteration=samples=0
    if args.checkpoint:
        payload=torch.load(args.checkpoint,map_location=env.device,weights_only=False)
        if payload['manifest']['task'] != manifest['task']:raise ValueError('Wrong task checkpoint')
        if payload['manifest'].get('recipe') != manifest['recipe'] and not (args.mode=='evaluate' and payload['manifest'].get('recipe')=='s3-v1'):
            raise ValueError('Only the original V1 policy may be re-evaluated under the corrected success gate')
        if args.mode=='train' and payload['manifest']['source_sha256']!=hashes: raise ValueError('Changed source requires fresh weights')
        model.load_state_dict(payload['model']);iteration=payload['iteration'];samples=payload['samples']
        model.noise_ceiling_factor=payload['noise_ceiling_factor']
        if args.mode=='train':
            ppo.actor_opt.load_state_dict(payload['actor_optimizer']);ppo.critic_opt.load_state_dict(payload['critic_optimizer']);ppo.actor_lr=payload['actor_lr']
            torch.set_rng_state(payload['rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in payload['cuda_rng']])
    if args.mode=='evaluate':
        if not args.checkpoint:raise ValueError('Evaluation requires a checkpoint')
        report=evaluate(env,model,args.seed);atomic_json(args.output/'evaluation.json',report);print('EVALUATION',json.dumps(report),flush=True);return
    stop_requested=False
    def stop(*unused):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def checkpoint(name):
        save(args.output/name,dict(model=model.state_dict(),actor_optimizer=ppo.actor_opt.state_dict(),critic_optimizer=ppo.critic_opt.state_dict(),
            iteration=iteration,samples=samples,actor_lr=ppo.actor_lr,noise_ceiling_factor=model.noise_ceiling_factor,
            manifest=manifest,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    checkpoint('initial.pt')
    atomic_json(args.output/'fresh-start-proof.json',dict(checkpoint=None if args.checkpoint is None else str(args.checkpoint),iteration=iteration,samples=samples,
        actor_optimizer_states=len(ppo.actor_opt.state),critic_optimizer_states=len(ppo.critic_opt.state),onehot=[int(i==stage-1) for i in range(4)],
        seed=args.seed,source_sha256=hashes,initialization='random actor/critic; reset bias only; no preceding-policy weights or reference actions'))
    obs=env.reset(args.seed); start=time.time();recent=[];best=(-1.,-1.)
    from torch.utils.tensorboard import SummaryWriter
    writer=SummaryWriter(str(args.output/'tensorboard'))
    try:
        while iteration < args.updates and not stop_requested:
            began=time.time();obs,tensors,info,term_batches=collect_rollout(env,model,obs,args.horizon)
            ob,ac,lp,val,rw,dn,mu,sd=tensors
            with torch.no_grad():
                advantage,returns=gae(rw,val,dn,model.value(obs),.995,.95)
                ids=torch.linspace(0,ob.shape[0]*ob.shape[1]-1,64,device=env.device).long()
                baseline_error=audit_values(val.flatten()[ids],model.value(ob.flatten(0,1)[ids]),model.value_scale)
                ev=float(1.-(returns-val).var(unbiased=False)/returns.var(unbiased=False).clamp_min(1e-8))
            metrics=ppo.update(tuple(v.flatten(0,1) for v in (ob,ac,lp,val,advantage,returns,mu,sd)),iteration+1)
            iteration+=1;samples+=args.horizon*args.num_envs
            recent.extend(env.completed);env.completed.clear();recent=recent[-max(8192,4*args.num_envs):]
            s=info['state'];term_stats={k:torch.stack(v) for k,v in term_batches.items()}
            metrics.update(iteration=iteration,samples=samples,seconds=time.time()-began,elapsed=time.time()-start,
                reward=float(rw.mean()),reward_std=float(rw.std()),episodes=len(recent),
                success_rate=sum(e['success'] for e in recent)/max(1,len(recent)),failure_rate=sum(e['failed'] for e in recent)/max(1,len(recent)),
                episode_mean_clearance=float(np.mean([e['clearance'] for e in recent])) if recent else 0.,
                episode_max_progress=float(np.mean([e['max_progress'] for e in recent])) if recent else 0.,
                state={k:float(s[k].mean()) for k in ('clearance','tilt','xy_drift','height_error','speed','spin','body_force','arm_table_force','platform_load')},
                bottom_load_N=s['bottom_load'].mean(0).tolist(),palm_load_N=s['palm_load'].mean(0).tolist(),thumb_side_load_N=s['thumb_side_load'].mean(0).tolist(),
                side_support_load_N=s['side_support_load'].mean(0).tolist(),finger_count=s['finger_count'].float().mean(0).tolist(),
                terms={k:float(v[:,0].mean()) for k,v in term_stats.items()},
                term_std={k:float((v[:,1].mean()-v[:,0].mean().square()).clamp_min(0.).sqrt()) for k,v in term_stats.items()},
                critic_storage_max_error=baseline_error,gae_value_explained_variance=ev,gpu_allocated_mb=torch.cuda.memory_allocated()/2**20)
            with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
            atomic_json(args.output/'status.json',metrics)
            for key,value in metrics.items():
                if isinstance(value,(int,float)):writer.add_scalar(key,value,iteration)
            for key in ('terms','term_std','state'):
                for name,value in metrics[key].items():writer.add_scalar(key+'/'+name,value,iteration)
            if iteration==1 or iteration%10==0:print(f"U{iteration} success={metrics['success_rate']:.3f} reward={metrics['reward']:.4f} clearance={metrics['state']['clearance']:.4f} bottom={metrics['bottom_load_N']} palm={metrics['palm_load_N']} sec={metrics['seconds']:.2f}",flush=True)
            if iteration%args.save_every==0:
                checkpoint('latest.pt');checkpoint(f'model-{iteration}.pt')
                old=sorted(args.output.glob('model-*.pt'),key=lambda p:int(p.stem.split('-')[-1]))
                for path in old[:-3]:path.unlink()
            if args.eval_every and iteration%args.eval_every==0:
                rng,crng=torch.get_rng_state(),torch.cuda.get_rng_state_all()
                report=evaluate(env,model,args.seed+100000)
                torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng)
                obs=env.reset();env.completed.clear()
                atomic_json(args.output/f'eval-{iteration}.json',report)
                score=(report['success_rate'],report['mean_max_progress'])
                if score>best:best=score;checkpoint('best.pt');atomic_json(args.output/'best.json',dict(iteration=iteration,**report))
                print('EVAL',iteration,json.dumps(report),flush=True)
            if torch.cuda.mem_get_info()[0]<2*1024**3:stop_requested=True;print('Own run stopping: less than 2 GiB free VRAM',flush=True)
    finally:
        checkpoint('latest.pt');writer.close()
        atomic_json(args.output/'exit.json',dict(iteration=iteration,samples=samples,signal_requested=stop_requested,finished_budget=iteration>=args.updates,elapsed=time.time()-start))


def evaluate(env,model,seed):
    import torch
    from . import logic
    from .logic import initial_gate
    bank=env.bank;env.bank=None
    # Every fresh candidate is physically settled and qualified before rollout.
    obs=env.reset(seed);env.physics(150);env.set_reference();initial=env.state();valid=initial_gate(initial,env.stage)
    obs=env.observation(initial);alive=valid.clone();success=torch.zeros_like(valid);failed=torch.zeros_like(valid)
    maximum=torch.zeros(env.num_envs,device=env.device);airborne=torch.zeros_like(valid)
    palm_seen=torch.zeros(env.num_envs,2,dtype=torch.bool,device=env.device);side_seen=torch.zeros_like(palm_seen)
    old_dwell=torch.zeros(env.num_envs,dtype=torch.long,device=env.device);old_success=torch.zeros_like(valid)
    side_sum=torch.zeros(env.num_envs,2,device=env.device);palm_sum=side_sum.clone();bottom_sum=side_sum.clone();active_count=torch.zeros(env.num_envs,device=env.device)
    forbidden_writes=[]
    def forbid(*unused,**kwargs):
        forbidden_writes.append(True);raise RuntimeError('Object assistance forbidden during evaluation')
    original_methods={name:getattr(env.box,name) for name in ('write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque')}
    for name in original_methods:setattr(env.box,name,forbid)
    with torch.no_grad():
        for _ in range(env.max_steps):
            obs,_,done,info=env.step(model.actor(obs),auto_reset=False)
            s=info['state'];palm_seen|=alive[:,None]&(s['palm_load']>.015*s['weight'][:,None]);side_seen|=alive[:,None]&(s['side_support_load']>.015*s['weight'][:,None])
            old_dwell=torch.where(logic.palm_success_gate(s,3),old_dwell+1,0);old_success|=alive&(old_dwell>=25)
            side_sum+=s['side_support_load']*alive[:,None];palm_sum+=s['palm_load']*alive[:,None];bottom_sum+=s['bottom_load']*alive[:,None];active_count+=alive
            maximum=torch.maximum(maximum,torch.where(alive,env.progress,0.))
            airborne |= alive&(info['state']['clearance']>.035);success |= alive&info['success'];failed |= alive&info['failed'];alive &= ~done
            if not alive.any():break
    for name,method in original_methods.items():setattr(env.box,name,method)
    env.bank=bank
    n=int(valid.sum());p=int(success.sum())/max(1,n);z=1.95996398454
    lower=(p+z*z/(2*max(1,n))-z*((p*(1-p)+z*z/(4*max(1,n)))/max(1,n))**.5)/(1+z*z/max(1,n))
    return dict(seed=seed,candidates=env.num_envs,qualified_initial_states=n,rejected_initial_states=env.num_envs-n,
        successes=int(success.sum()),failures=int(failed.sum()),success_rate=p,wilson95_lower=lower,
        airborne=int(airborne.sum()),palm_seen_each=palm_seen.sum(0).tolist(),side_support_seen_each=side_seen.sum(0).tolist(),
        strict_palm_successes_before_termination=int(old_success.sum()),
        mean_palm_N=(palm_sum/active_count[:,None].clamp_min(1.))[valid].mean(0).tolist(),
        mean_side_support_N=(side_sum/active_count[:,None].clamp_min(1.))[valid].mean(0).tolist(),
        mean_bottom_N=(bottom_sum/active_count[:,None].clamp_min(1.))[valid].mean(0).tolist(),
        box_state_or_force_writes=len(forbidden_writes),required_each_side_weight_fraction=.015,fixed_hold_seconds=env.dwell_steps*env.step_dt,mean_max_progress=float(maximum[valid].mean()) if n else 0.,
        scope='first episode; deterministic mean actions; fresh settled fixture DR, conditional on qualified initial contact')

