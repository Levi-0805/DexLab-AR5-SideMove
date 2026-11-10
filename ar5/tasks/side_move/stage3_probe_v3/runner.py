"""Shared ordinary PPO runner for separate lifting and holding probes."""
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
    p.add_argument('mode',choices=['validate','check','train','evaluate'])
    p.add_argument('--num-envs',type=int,default=256)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--eval-bank',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--horizon',type=int,default=64)
    p.add_argument('--minibatch',type=int,default=8192)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--episode-seconds',type=float,default=8.)
    p.add_argument('--arm-noise-mm',type=float,default=20.)
    p.add_argument('--seed',type=int,default=20261114)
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
    from .ppo import ActorCritic,PPO,collect_rollout,gae
    from ar5.tasks.side_move.audit import audit_values
    torch.set_num_threads(4); torch.manual_seed(args.seed);np.random.seed(args.seed)
    from .bank import load_bank
    payload=load_bank(args.bank,8192 if args.mode=='train' else 1)
    bank=payload['states']
    evaluation_payload=load_bank(args.eval_bank,1) if args.eval_bank else payload
    env=LiftEnv(stage,args.num_envs,args.device,args.seed,payload,args.episode_seconds,True,args.arm_noise_mm)
    env.evaluation_payload=evaluation_payload
    root=ROOT
    files=sorted((root/'ar5/tasks/side_move').rglob('*.py'))+[root/'scripts/side_move/stage3_probe_v3.py',root/'configs/SidePivotKinematics.json',root/'assets/AR5/joint_config.json']
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for name,sha in payload['provenance']['stage2_source_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:raise ValueError('Changed Stage2 producer source')
    manifest=dict(task=f'SideMove/Stage{stage}Probe',recipe='s3-v3',algorithm='pure PPO; exact Stage2 terminal resets; no teacher actions or weights',
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},source_sha256=hashes,
        obs_dim=env.observation_dim,actions=26,actor_hidden=[512,256,128],critic_hidden=[512,256,128],
        onehot=[int(i==stage-1) for i in range(4)],physics_hz=300,policy_hz=50,action_mapping='clamp(action*scale,limits), zero offset',
        action_scale=env.scale.tolist(),initial_std_rad=(env.scale*env.initial_std).tolist(),ready=env.ready.tolist(),
        bank_count=len(bank['q']),bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(),
        evaluation_bank_sha256=hashlib.sha256((args.eval_bank or args.bank).read_bytes()).hexdigest(),
        reset_origin=payload['provenance'],pid=os.getpid(),gpu=torch.cuda.get_device_name(),
        fixed_hold_seconds=logic.HOLD_SECONDS[stage],holding_curriculum=False,
        reward=dict(object_max=.050,grasp_max=.070,stable_max=.040,time=-.006,success=40.,failure=-3.,potential=False))
    atomic_json(args.output/'manifest.json',manifest)
    def save(path,data):
        tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
    if args.mode=='validate':
        from .validation import validate
        validate(env,args.output)
        return
    model=ActorCritic(env.observation_dim,env.ready/env.scale,env.initial_std).to(env.device)
    if args.mode=='check':
        from .validation import summary,require_exact_reset
        reset_errors=require_exact_reset(env)
        indices=torch.arange(env.num_envs)
        env.reset_from_indices(indices)
        indexed_reset_errors=require_exact_reset(env)
        assert torch.equal(env.bank_index.cpu(),indices)
        env.physics(6);initial=env.state(); valid=logic.initial_gate(initial,stage)
        assert valid.all(),summary(initial)
        observation,tensors,info,_=collect_rollout(env,model,env.observation(),8)
        obs,_,_,values,*_=tensors
        with torch.no_grad(): error=audit_values(values.flatten(),model.value(obs.flatten(0,1)),model.value_scale)
        untouched=env.robot.data.joint_pos[1:].clone(); env.reset(ids=torch.tensor([0],device=env.device))
        assert torch.equal(untouched,env.robot.data.joint_pos[1:])
        assert torch.isfinite(observation).all() and torch.isfinite(tensors[4]).all()
        atomic_json(args.output/'check.json',dict(initial_valid=int(valid.sum()),count=env.num_envs,partial_reset_isolated=True,reset_max_errors=reset_errors,indexed_reset_max_errors=indexed_reset_errors,
            critic_storage_max_error=error,obs_dim=env.observation_dim,onehot=[int(i==stage-1) for i in range(4)],finite=True))
        print('CHECK PASS',flush=True);return
    ppo=PPO(model,args.minibatch,args.epochs)
    iteration=samples=0
    if args.checkpoint:
        payload=torch.load(args.checkpoint,map_location=env.device,weights_only=False)
        if payload['manifest']['task'] != manifest['task']:raise ValueError('Wrong task checkpoint')
        if payload['manifest'].get('recipe') != manifest['recipe']:raise ValueError('Checkpoint reward/observation recipe differs')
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
                bottom_load_N=s['bottom_load'].mean(0).tolist(),palm_load_N=s['palm_load'].mean(0).tolist(),finger_count=s['finger_count'].float().mean(0).tolist(),
                palm_contact_fraction=(s['palm_load']>.05*s['weight'][:,None]).float().mean(0).tolist(),
                thumb_clearance_m=s['thumb_clearance'].mean(0).tolist(),wrist_margin_rad=s['wrist_margin'].mean(0).tolist(),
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
    training_bank,training_payload,training_states=env.bank,env.endpoint_payload,env.endpoint_states
    env.bank=env.evaluation_payload['states'];env.endpoint_payload=env.evaluation_payload;env.endpoint_states=env.bank
    generator=torch.Generator().manual_seed(seed)
    indices=torch.randperm(len(env.bank['q']),generator=generator)
    if env.num_envs>len(indices):
        raise ValueError('Evaluation must not exceed the number of distinct held-out endpoints')
    indices=indices[:env.num_envs]
    obs=env.reset_from_indices(indices)
    from .validation import require_exact_reset
    reset_errors=require_exact_reset(env)
    # No settling or filtering: every draw is a certified actual terminal.
    success=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    failed=torch.zeros_like(success);alive=~success
    airborne=torch.zeros_like(success);maximum=torch.zeros(env.num_envs,device=env.device)
    palm_seen=torch.zeros(env.num_envs,2,dtype=torch.bool,device=env.device)
    palm_together=torch.zeros_like(success)
    with torch.no_grad():
        for _ in range(env.max_steps):
            obs,_,done,info=env.step(model.actor(obs),auto_reset=False)
            s=info['state'];contact=s['palm_load']>.05*s['weight'][:,None]
            palm_seen|=alive[:,None]&contact;palm_together|=alive&contact.all(-1)
            maximum=torch.maximum(maximum,torch.where(alive,env.progress,0.))
            airborne|=alive&(s['clearance']>.035)
            success|=alive&info['success'];failed|=alive&info['failed'];alive&=~done
            if not alive.any():break
    env.bank,env.endpoint_payload,env.endpoint_states=training_bank,training_payload,training_states
    n=env.num_envs;p=int(success.sum())/n;z=1.95996398454
    lower=(p+z*z/(2*n)-z*((p*(1-p)+z*z/(4*n))/n)**.5)/(1+z*z/n)
    return dict(seed=seed,candidates=n,qualified_initial_states=n,rejected_initial_states=0,
        successes=int(success.sum()),failures=int(failed.sum()),success_rate=p,wilson95_lower=lower,
        airborne=int(airborne.sum()),fixed_hold_seconds=.5,mean_max_progress=float(maximum.mean()),
        palm_seen_each=palm_seen.sum(0).tolist(),palm_seen_both=int(palm_seen.all(-1).sum()),
        palm_seen_together=int(palm_together.sum()),unique_endpoint_count=len(indices),
        required_each_palm_weight_fraction=.05,minimum_lift_height_gain_m=.065,
        reset_max_errors=reset_errors,
        scope='First episode; deterministic mean actions; exact certified Stage2 terminal draws; no synthetic DR, settling, or success filtering.',
        evaluation_terminal_source=env.evaluation_payload['provenance'])
