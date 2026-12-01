"""Whole-hand warmup with a measured-contact gate before full-task merging."""
import argparse,json,sys,time,hashlib,signal,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('artifacts/wholehand_20261201'))
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--updates',type=int,default=1500)
p.add_argument('--horizon',type=int,default=64)
p.add_argument('--eval-every',type=int,default=100)
p.add_argument('--resume',type=Path)
p.add_argument('--transfer',type=Path,required=True)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();app=AppLauncher(a)
try:
    import torch
    from ar5.tasks.side_move.joint import runner
    from ar5.tasks.side_move.joint.ppo import IndependentPPO
    from ar5.tasks.side_move.fourfinger_training import ResidualBundle
    from ar5.tasks.side_move.wholehand import WholeHandPreparedEnv as PreparedGraspEnv
    torch.set_num_threads(4);torch.manual_seed(2026113003)
    a.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.inputs/'config.json').read_text())
    cfg.update(actor_lr=5e-6,actor_lr_by_stage=[5e-6]*4,min_actor_lr_by_stage=[1e-7]*4,critic_lr=3e-4,epochs=3,minibatch=4096)
    payload,_=runner.load_banks(ROOT/cfg['bank_path'])
    native,_,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
    seeds=torch.load(a.inputs/'seeds.pt',map_location='cpu',weights_only=False)
    env=PreparedGraspEnv(native,seeds)
    bundle=ResidualBundle(env.observation_dim,a.device)
    transferred=torch.load(a.transfer,map_location=a.device,weights_only=False)
    with torch.no_grad():
        for k,p in enumerate(bundle.policies):
            for name,v in p.actor.state_dict().items():
                key=f'policies.{k}.actor.{name}'
                v.copy_(transferred['model'][key])
            # New thumb reference changes the objective. Start at the proven
            # controller, retaining the old learned hidden features only.
            p.actor[-1].weight.zero_();p.actor[-1].bias.zero_()
            p.initial_std.fill_(.04);p.log_std.fill_(torch.tensor(.04).log())
    ppo=IndependentPPO(bundle,cfg)
    obs=env.observation()
    for k,p in enumerate(bundle.policies):
        p.norm.update(obs[obs[:,-4:].argmax(-1)==k,:-4])
    source={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),ROOT/'ar5/tasks/side_move/fourfinger_training.py',ROOT/'ar5/tasks/side_move/hand_synergy.py',ROOT/'ar5/tasks/side_move/wholehand.py']}
    manifest=dict(task='wholehand-natural-thumb-warmup-v1',config=cfg,actions=22,observations=env.observation_dim,
        reference='Native IK 6 cm / 3 s smooth lift; bounded residual policy, not standalone end-to-end policy',
        success='Both hands four-finger support plus distal thumb side-normal >2% weight, natural thumb angles, actual lift >4.5 cm and 3 s hold',transfer_iteration=transferred['iteration'],transfer_sha256=hashlib.sha256(a.transfer.read_bytes()).hexdigest(),transfer='Actor hidden features only; zero residual head on newly certified whole-hand reference, fresh critics/optimizers',
        scope=seeds['scope'],source_sha256=source,seed_sha256=hashlib.sha256((a.inputs/'seeds.pt').read_bytes()).hexdigest(),
        physics_hz=round(1/native.base.physics_dt),policy_hz=50,num_envs=a.num_envs,target=a.updates,
        model_sha256=native.base.lab.fingerprints(),native_validation=native.base.lab.native_validation)
    runner.atomic_json(a.output/'manifest.json',manifest)
    start=0
    if a.resume:
        saved=torch.load(a.resume,map_location=a.device,weights_only=False)
        if saved['manifest']['source_sha256']!=source:raise ValueError('Resume source mismatch')
        bundle.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo']);start=saved['iteration']
    stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    def checkpoint(i):
        runner.save(a.output/'latest.pt',dict(iteration=i,model=bundle.state_dict(),ppo=ppo.state_dict(),manifest=manifest))
    @torch.no_grad()
    def evaluate(i,stochastic=False):
        env.reset(seed=2026120104+(17 if stochastic else 0),fixed_stage=2)
        alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
        lifts=torch.zeros_like(alive);wins=lifts.clone();speed=[];task_speed=[];settle_failures=0
        for _ in range(800):
            action=bundle.act(env.observation(),env.noise_factor(),deterministic=not stochastic)[0]
            _,_,_,info=env.step(action,autoreset=False)
            lifts|=alive&info['success']&(info['stage']==2)
            wins|=alive&info['success']&(info['stage']==3)
            speed.append(info['speed'][alive].cpu())
            task_speed.append(info['speed'][alive&~info['settling']].cpu())
            settle_failures+=int((alive&info['settling']&(info['failed']|info['timeout'])).sum())
            alive &= ~(info['failed']|info['timeout']|wins)
            if not alive.any():break
        row=dict(iteration=i,candidates=env.num_envs,lift=int(lifts.sum()),lift_hold=int(wins.sum()),
            full_chain=False,source_pose_count=1,seed_count=2,development_only=True,object_write_attempts=env.attempted_writes,
            speed_p95_m_s=float(torch.cat(speed).quantile(.95)),speed_max_m_s=float(torch.cat(speed).max()),stochastic=stochastic,wholehand_required=True,task_speed_max_m_s=float(torch.cat(task_speed).max()),settling_failures=settle_failures,initial_reset_settling_seconds=.5)
        runner.atomic_json(a.output/f'eval-{i}{"-stochastic" if stochastic else ""}.json',row)
        print('WHOLEHAND_EVAL',json.dumps(row),flush=True)
        env.completed.clear();return row,env.reset()
    last_eval=None
    # Fixed-policy baseline is measured separately from actual PPO updates.
    if start==0:last_eval,obs=evaluate(0)
    began=time.time();last_report=0
    for i in range(start+1,a.updates+1):
        t=time.time();obs,batch,terms,info,error=runner.collect(env,bundle,ppo,obs,a.horizon)
        stats=ppo.update(batch)
        if not torch.isfinite(obs).all():raise RuntimeError('Nonfinite observation')
        completed=env.completed;env.completed=[]
        row=dict(iteration=i,target=a.updates,phase='wholehand_warmup',elapsed_seconds=time.time()-began,
            update_seconds=time.time()-t,stats=stats,critic_storage_error=error,object_write_attempts=env.attempted_writes,
            four_finger_fraction_last_step=float(info['four'].float().mean()),wholehand_fraction_last_step=float(info['wholehand'].float().mean()),
            mean_speed_last_step=float(info['speed'].mean()),episodes={str(k):dict(attempts=sum(x['stage']==k for x in completed),success=sum(x['stage']==k and x['success'] for x in completed)) for k in (2,3)},
            gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20,last_evaluation=last_eval)
        runner.atomic_json(a.output/'status.json',row)
        with (a.output/'metrics.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
        print('WHOLEHAND_UPDATE',i,'seconds',round(row['update_seconds'],2),'four',round(row['four_finger_fraction_last_step'],3),flush=True)
        if i%50==0 or i<=2 or i==a.updates or stop[0]:checkpoint(i)
        if i==2 or i%a.eval_every==0 or i==a.updates:
            last_eval,obs=evaluate(i)
            noisy,obs=evaluate(i,True)
            qualified=all(r['lift_hold']/r['candidates']>.90 and r['task_speed_max_m_s']<.12 and r['settling_failures']==0 and r['object_write_attempts']==0 for r in [last_eval,noisy])
            if qualified:
                checkpoint(i)
                runner.atomic_json(a.output/'hand-ready.json',dict(iteration=i,deterministic=last_eval,stochastic=noisy,
                    checkpoint_sha256=hashlib.sha256((a.output/'latest.pt').read_bytes()).hexdigest(),
                    scope='Narrow measured whole-hand seeds only; permits full-task integration experiment, not workspace acceptance'))
                break
            if i%500==0:
                previous=[json.loads(q.read_text()) for q in a.output.glob('eval-*.json') if 'stochastic' not in q.stem and i-500<=int(q.stem.split('-')[1])<i]
                plateau=bool(previous) and last_eval['lift_hold']/last_eval['candidates']<=max(v['lift_hold']/v['candidates'] for v in previous)
                runner.atomic_json(a.output/f'brief-{i}.json',dict(evaluation=last_eval,plateau_500=plateau,
                    next_action='Review finger load balance, exploration and seed diversity before expanding; seed success is not workspace coverage' if plateau else 'Continue stability curriculum; collect new source poses before any range claim'))
        if stop[0]:break
    checkpoint(i)
    runner.atomic_json(a.output/'finished.json',dict(iteration=i,target=a.updates,interrupted=stop[0]))
except BaseException:
    import traceback
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
