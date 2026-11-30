"""Isolated prepared-grasp four-finger slow residual PPO training."""
import argparse,json,sys,time,hashlib,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('artifacts/fourfinger_slow'))
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--updates',type=int,default=1500)
p.add_argument('--horizon',type=int,default=64)
p.add_argument('--eval-every',type=int,default=100)
p.add_argument('--resume',type=Path)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();app=AppLauncher(a)
try:
    import torch
    from ar5.tasks.side_move.joint import runner
    from ar5.tasks.side_move.joint.ppo import IndependentPPO
    from ar5.tasks.side_move.fourfinger_training import PreparedGraspEnv,ResidualBundle
    torch.set_num_threads(4);torch.manual_seed(2026113003)
    a.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.inputs/'config.json').read_text())
    cfg.update(actor_lr=3e-5,actor_lr_by_stage=[3e-5]*4,min_actor_lr_by_stage=[1e-7]*4,critic_lr=3e-4,epochs=3,minibatch=4096)
    payload,_=runner.load_banks(ROOT/cfg['bank_path'])
    native,_,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
    seeds=torch.load(a.inputs/'seeds.pt',map_location='cpu',weights_only=False)
    env=PreparedGraspEnv(native,seeds)
    bundle=ResidualBundle(env.observation_dim,a.device);ppo=IndependentPPO(bundle,cfg)
    obs=env.observation()
    for k,p in enumerate(bundle.policies):
        p.norm.update(obs[obs[:,-4:].argmax(-1)==k,:-4])
    source={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),ROOT/'ar5/tasks/side_move/fourfinger_training.py',ROOT/'ar5/tasks/side_move/hand_synergy.py']}
    manifest=dict(task='fourfinger-slow-prepared-grasp-v1',config=cfg,actions=22,observations=env.observation_dim,
        reference='Native IK 6 cm / 3 s smooth lift; bounded residual policy, not standalone end-to-end policy',
        success='Both hands: all four long fingers >1% weight, max share <55%; actual additional lift >4.5 cm then 3 s hold',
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
    def evaluate(i):
        env.reset(seed=2026113004,fixed_stage=2)
        alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
        lifts=torch.zeros_like(alive);wins=lifts.clone();speed=[]
        for _ in range(800):
            action=bundle.act(env.observation(),env.noise_factor(),deterministic=True)[0]
            _,_,_,info=env.step(action,autoreset=False)
            lifts|=alive&info['success']&(info['stage']==2)
            wins|=alive&info['success']&(info['stage']==3)
            speed.append(info['speed'][alive].cpu())
            alive &= ~(info['failed']|info['timeout']|wins)
            if not alive.any():break
        row=dict(iteration=i,candidates=env.num_envs,lift=int(lifts.sum()),lift_hold=int(wins.sum()),
            full_chain=False,source_pose_count=1,seed_count=2,development_only=True,object_write_attempts=env.attempted_writes,
            speed_p95_m_s=float(torch.cat(speed).quantile(.95)))
        runner.atomic_json(a.output/f'eval-{i}.json',row)
        print('FOURFINGER_EVAL',json.dumps(row),flush=True)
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
        row=dict(iteration=i,target=a.updates,phase='prepared_grasp_lift_hold',elapsed_seconds=time.time()-began,
            update_seconds=time.time()-t,stats=stats,critic_storage_error=error,object_write_attempts=env.attempted_writes,
            four_finger_fraction_last_step=float(info['four'].float().mean()),
            mean_speed_last_step=float(info['speed'].mean()),episodes={str(k):dict(attempts=sum(x['stage']==k for x in completed),success=sum(x['stage']==k and x['success'] for x in completed)) for k in (2,3)},
            gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20,last_evaluation=last_eval)
        runner.atomic_json(a.output/'status.json',row)
        with (a.output/'metrics.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
        print('FOURFINGER_UPDATE',i,'seconds',round(row['update_seconds'],2),'four',round(row['four_finger_fraction_last_step'],3),flush=True)
        if i%50==0 or i<=2 or i==a.updates or stop[0]:checkpoint(i)
        if i%a.eval_every==0 or i==a.updates:
            last_eval,obs=evaluate(i)
            if i%500==0:
                previous=[json.loads(q.read_text()) for q in a.output.glob('eval-*.json') if i-500<=int(q.stem.split('-')[1])<i]
                plateau=bool(previous) and last_eval['lift_hold']/last_eval['candidates']<=max(v['lift_hold']/v['candidates'] for v in previous)
                runner.atomic_json(a.output/f'brief-{i}.json',dict(evaluation=last_eval,plateau_500=plateau,
                    next_action='Review finger load balance, exploration and seed diversity before expanding; seed success is not workspace coverage' if plateau else 'Continue stability curriculum; collect new source poses before any range claim'))
        if stop[0]:break
    checkpoint(i)
    runner.atomic_json(a.output/'finished.json',dict(iteration=i,target=a.updates,interrupted=stop[0]))
finally:
    app.app.close()
