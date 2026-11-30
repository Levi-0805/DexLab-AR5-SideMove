"""Check, bank-build, train and evaluate the independent large-box stage1 task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def atomic_json(path, data):
    path = Path(path); temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n'); temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','build-bank','train','evaluate'])
    p.add_argument('--num-envs',type=int,default=256)
    p.add_argument('--bank-size',type=int,default=8192)
    p.add_argument('--bank',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--horizon',type=int,default=64)
    p.add_argument('--minibatch',type=int,default=4096)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--save-every',type=int,default=50)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--episode-seconds',type=float,default=12.)
    p.add_argument('--arm-noise-mm',type=float,default=30.,help='Initial aggregate palm/fingertip RMS exploration budget')
    p.add_argument('--noise-schedule',choices=['edge','fixed'],default='edge')
    p.add_argument('--seed',type=int,default=20261109)
    p.add_argument('--no-dr',action='store_true')
    p.add_argument('--video',action='store_true')
    p.add_argument('--video-env',type=int,default=0)
    p.add_argument('--reward-version',default='v7',choices=['v3','v4','v6','v7'])
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.output = args.output.resolve(); args.output.mkdir(parents=True,exist_ok=True)
    args.enable_cameras = args.enable_cameras or args.video
    app = AppLauncher(args)
    status = 0
    try:
        run(args)
    except BaseException as error:
        import traceback
        atomic_json(args.output/'error.json',dict(error=repr(error),traceback=traceback.format_exc()))
        traceback.print_exc(); status = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        # Kit can retain contact views at teardown; this standalone worker has
        # already flushed/atomically saved all of its requested artifacts.
        os._exit(status)


def run(args):
    import numpy as np
    import torch
    from ar5.tasks.side_move.stage1_probe.env import Stage1Env
    from ar5.tasks.side_move.stage1_probe.ppo import ActorCritic, PPO, gae, collect_rollout
    from ar5.tasks.side_move.stage1_probe import logic
    from ar5.tasks.side_move.audit import audit_values
    torch.set_num_threads(4); torch.manual_seed(args.seed); np.random.seed(args.seed)
    bank = None
    if args.bank:
        payload = torch.load(args.bank,map_location='cpu',weights_only=False)
        if not payload.get('validated') or payload.get('stage') != 1 or payload.get('fixture') != 'raised-left-10mm':
            raise ValueError('Training requires a physically validated stage1 global bank')
        bank = payload['states']
    if args.mode == 'train' and bank is None:
        raise ValueError('Build a validated 8192-state global bank before training')
    env = Stage1Env(args.num_envs,args.device,args.seed,bank,
                    args.episode_seconds,not args.no_dr,args.reward_version,args.arm_noise_mm)
    manifest = dict(stage=1,algorithm='isolated PPO; no LHTB mixing or bank replacement',
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        pid=os.getpid(),gpu=torch.cuda.get_device_name(),obs_dim=env.observation_dim,
        actor_hidden=[512,256,128],critic_hidden=[512,256,128],actions=26,
        action_order='L arm7, L hand6, R arm7, R hand6',action_mapping='q_target=clamp(action*scale,limits)',
        action_scale=env.scale.tolist(),initial_std_action=env.initial_std.tolist(),
        initial_std_rad=(env.scale*env.initial_std).tolist(),effective_lever_m=env.levers.tolist(),
        ready=env.ready.tolist(),onehot=[1,0,0],physics_hz=300,policy_hz=50,
        raw_gaussian=True,zero_offset=True,object_assistance=False,bank_states=0 if bank is None else len(bank['q']))
    root = Path(__file__).resolve().parents[2]
    source_files = ['ar5/tasks/side_move/stage1_probe/'+n+'.py' for n in ('logic','env','scene','ppo')]
    source_files += ['scripts/side_move/stage1_probe.py','ar5/tasks/side_move/audit.py','assets/AR5/joint_config.json','configs/SidePivotKinematics.json',
                     'assets/AR5/usd/configuration/ar5_b06_full_base.usd']
    manifest['source_sha256'] = {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_files}
    if args.reward_version == 'v6':
        manifest['fixed_reward'] = dict(version='v6',goal_width_m=.120,hold_width_m=.030,
            goal_cost=.060,contact_reward_max=.002,hold_reward=.080,potential_scale=20.,
            potential='progress*pose + .15*box_relative_approach + .15*broad_goal_pose',
            velocity_cost_max=.001,command_cost_max=.0005,right_overload_cost=0.,
            arm_velocity_limit=logic.ARM_VELOCITY_LIMIT,hand_velocity_limit=logic.HAND_VELOCITY_LIMIT,
            contact_speed_budget_mps=logic.CONTACT_SPEED_BUDGET,command_slew_budget_mps=logic.COMMAND_SPEED_BUDGET,
            finger_lever_m=logic.FINGER_LEVER,success_bonus=40.,failure_cost=3.,time_cost=.006,
            hand_frame='current box rotation and translation; admissible palm corridors',
            goal_frame='current randomized table edge, stage1 endpoint')
    if args.reward_version == 'v7':
        manifest['fixed_reward'] = dict(version='v7',potential=False,approach_reward=False,
            pose_progress_reward=.080,left_push_reward=.015,right_bottom_reward=.020,hold_reward=.040,
            hold_width_m=.040,left_contact_fades_at_goal=True,right_support_saturates_at_weight_fraction=.14,
            velocity_cost_max=.001,action_slew_cost=0.,command_limit_huber_weight=.002,
            command_limit_huber_width_rad=.050,success_bonus=40.,failure_cost=3.,time_cost=.006,
            command_mapping='unchanged zero-offset absolute Gaussian joint targets; no action filter',
            goal_frame='current randomized table edge, linear goal-distance score over full transfer',
            collection='dedicated collector stores neural critic values; runtime baseline check each update')
    atomic_json(args.output/'manifest.json',manifest)

    def save(path,data):
        temporary = path.with_suffix('.tmp'); torch.save(data,temporary); temporary.replace(path)

    if args.mode == 'check':
        obs = env.reset(args.seed)
        action = (env.ready/env.scale).repeat(env.num_envs,1)
        for _ in range(100):
            obs,reward,done,info = env.step(action)
            assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        s = info['state']
        repeat_error = float((env.targets-env.ready).abs().max())
        untouched = env.robot.data.joint_pos[1:].clone()
        env.reset(ids=torch.tensor([0],device=env.device))
        assert torch.equal(untouched,env.robot.data.joint_pos[1:])
        receipt = dict(finite=True,partial_reset_isolated=True,steps=100,
            table_support_N=float(s['platform_load'].mean()),
            body_force_N=float(s['body_force'].max()),arm_table_force_N=float(s['arm_table_force'].max()),
            bottom_load_N=s['bottom_load'].mean(0).tolist(),finger_count=s['finger_count'].float().mean(0).tolist(),
            hand_table_N=s['hand_table_force'].mean(0).tolist(),
            observation_shape=list(obs.shape),absolute_repeat_error=repeat_error,
            box_pos=s['pos'].mean(0).tolist(),joint_names=env.robot.joint_names)
        assert receipt['table_support_N'] > 7.,receipt
        assert receipt['body_force_N'] < 2. and receipt['arm_table_force_N'] < 2.,receipt
        check_model = ActorCritic(env.observation_dim,env.ready/env.scale,env.initial_std).to(env.device)
        _,check_tensors,_,_ = collect_rollout(env,check_model,env.observation(),4)
        check_obs,_,_,check_values,_,_,_,_ = check_tensors
        with torch.no_grad(): check_expected = check_model.value(check_obs.flatten(0,1)).reshape_as(check_values)
        audit_values(check_values,check_expected,check_model.value_scale)
        receipt['neural_critic_storage_max_error'] = float((check_values-check_expected).abs().amax())
        receipt['neural_critic_collection_steps'] = 4
        atomic_json(args.output/'check.json',receipt); print('CHECK',receipt,flush=True)
        return

    if args.mode == 'build-bank':
        if args.bank_size < 8192: raise ValueError('Global bank must contain at least 8192 states')
        accepted = []; count = attempts = 0
        while count < args.bank_size:
            size = min(env.num_envs,args.bank_size-count)
            states = env.make_seeds(size,args.seed+attempts)
            ids = torch.arange(size,device=env.device)
            env.restore(states,ids)
            env.physics(60)
            s = env.state()
            valid = (s['center_height_error'].abs()<.003) & (s['speed']<.03) & (s['spin']<.2)
            valid &= (s['body_force']<1.) & (s['arm_table_force']<1.) & (s['platform_load']>.8*s['weight'])
            valid &= s['hand_table_force'].sum(-1) < .5
            valid &= (env.robot.data.joint_pos[:,env.ids]-env.targets).abs().amax(-1)<.08
            passed = ids[valid[:size]]
            accepted.append(env.capture(passed)); count += len(passed); attempts += size
            atomic_json(args.output/'bank-progress.json',dict(validated=count,attempted=attempts,required=args.bank_size))
            print(f'BANK validated={count}/{args.bank_size} attempted={attempts}',flush=True)
            if attempts > args.bank_size*5: raise RuntimeError('Bank validation rejection exhausted')
        combined = {k:torch.cat([s[k] for s in accepted])[:args.bank_size] for k in accepted[0]}
        payload = dict(stage=1,fixture='raised-left-10mm',validated=True,states=combined,count=args.bank_size,attempted=attempts,
                       settle_physics_steps=60,seed=args.seed,manifest=manifest)
        save(args.output/'global-bank.pt',payload)
        atomic_json(args.output/'bank.json',dict(fixture='raised-left-10mm',count=args.bank_size,attempted=attempts,
            validated=True,settle_physics_steps=60,fields={k:list(v.shape) for k,v in combined.items()}))
        return

    model = ActorCritic(env.observation_dim,env.ready/env.scale,env.initial_std,
                       edge_noise_schedule=args.noise_schedule=='edge').to(env.device)
    ppo = PPO(model,args.minibatch,args.epochs)
    iteration,total_samples = 0,0
    if args.checkpoint:
        payload = torch.load(args.checkpoint,map_location=env.device,weights_only=False)
        if payload['reward_version'] != args.reward_version:
            raise ValueError('Set --reward-version to match the checkpoint and its observation landmarks')
        if args.mode == 'train' and payload['manifest'].get('source_sha256') != manifest['source_sha256']:
            raise ValueError('A changed recipe/source requires a fresh training run with no checkpoint')
        model.load_state_dict(payload['model']); iteration = payload['iteration']
        previous_args = payload['manifest']['args']
        total_samples = payload.get('samples',iteration*previous_args['num_envs']*previous_args['horizon'])
        model.noise_ceiling_factor = payload['noise_ceiling_factor']
        if args.mode == 'evaluate':
            model.edge_noise_schedule = payload.get('noise_schedule','fixed') == 'edge'
        if args.mode == 'train':
            ppo.actor_opt.load_state_dict(payload['actor_optimizer'])
            ppo.critic_opt.load_state_dict(payload['critic_optimizer'])
            ppo.actor_lr = payload['actor_lr']
            torch.set_rng_state(payload['rng'].cpu()); torch.cuda.set_rng_state_all([s.cpu() for s in payload['cuda_rng']])
    if args.mode == 'evaluate':
        if not args.checkpoint: raise ValueError('--checkpoint is required')
        # Fresh DR not sampled from the training bank; exactly the first episode
        # per vector lane contributes to the reported denominator.
        env.bank = None
        report = evaluate(env,model,args.seed,args.output,args.video,args.video_env)
        report.update(checkpoint=str(args.checkpoint.resolve()),iteration=iteration)
        atomic_json(args.output/'evaluation.json',report)
        print('EVALUATION',{k:v for k,v in report.items() if not isinstance(v,list)},flush=True)
        return

    stop_requested = False
    def stop(*unused):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    def checkpoint(name):
        save(args.output/name,dict(model=model.state_dict(),actor_optimizer=ppo.actor_opt.state_dict(),
            critic_optimizer=ppo.critic_opt.state_dict(),actor_lr=ppo.actor_lr,iteration=iteration,samples=total_samples,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            noise_ceiling_factor=model.noise_ceiling_factor,manifest=manifest,bank_path=str(args.bank),
            reward_version=args.reward_version,noise_schedule=args.noise_schedule))
    checkpoint('initial.pt')
    if not args.checkpoint:
        atomic_json(args.output/'fresh-start-proof.json',dict(checkpoint=None,iteration=iteration,samples=total_samples,
            actor_optimizer_states=len(ppo.actor_opt.state),critic_optimizer_states=len(ppo.critic_opt.state),
            initialization='random Actor/Critic; static READY output bias only',seed=args.seed,
            source_sha256=manifest['source_sha256'],reward_version=args.reward_version))
    obs = env.reset(args.seed)
    start = time.time(); recent = []; best = (-1.,-1.)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(args.output/'tensorboard'))
    try:
        while iteration < args.updates and not stop_requested:
            began = time.time()
            obs,tensors,info,term_batches = collect_rollout(env,model,obs,args.horizon)
            ob,ac,lp,val,rw,dn,mu,sd = tensors
            with torch.no_grad(): advantage,returns = gae(rw,val,dn,model.value(obs),.995,.95)
            flatten = lambda x:x.flatten(0,1)
            # Audit a spread of actual production samples before any optimizer
            # or PopArt change. Detect baseline corruption immediately.
            audit_ids = torch.linspace(0,ob.shape[0]*ob.shape[1]-1,64,device=env.device).long()
            with torch.no_grad():
                audited_values = model.value(flatten(ob)[audit_ids])
                stored_values = flatten(val)[audit_ids]
                baseline_error = float((audited_values-stored_values).abs().amax())
                audit_values(stored_values,audited_values,model.value_scale)
                gae_ev = float(1.-(returns-val).var(unbiased=False)/returns.var(unbiased=False).clamp_min(1e-8))
            metrics = ppo.update(tuple(flatten(x) for x in (ob,ac,lp,val,advantage,returns,mu,sd)),iteration+1)
            iteration += 1
            total_samples += args.horizon*args.num_envs
            recent.extend(env.completed); env.completed.clear(); recent = recent[-max(8192,4*args.num_envs):]
            s = info['state']; terms = info['terms']
            term_stats = {k:torch.stack(v) for k,v in term_batches.items()}
            term_means = {k:v[:,0].mean() for k,v in term_stats.items()}
            metrics.update(iteration=iteration,samples=total_samples,
                seconds=time.time()-began,elapsed=time.time()-start,reward=float(rw.mean()),
                reward_std=float(rw.std()),episodes=len(recent),
                success_rate=sum(e['success'] for e in recent)/max(1,len(recent)),
                failure_rate=sum(e['failed'] for e in recent)/max(1,len(recent)),
                episode_max_progress=float(np.mean([e['max_progress'] for e in recent])) if recent else 0.,
                state={k:float(s[k].float().mean()) for k in ('com_edge','left_gap','tilt','speed','spin','left_push','right_block','body_force','arm_table_force','platform_load')},
                right_bottom_N=float(s['bottom_load'][:,1].mean()),
                hand_table_N=s['hand_table_force'].mean(0).tolist(),
                terms={k:float(v) for k,v in term_means.items()},
                term_std={k:float((v[:,1].mean()-term_means[k].square()).clamp_min(0.).sqrt()) for k,v in term_stats.items()},
                term_max={k:float(v[:,2].amax()) for k,v in term_stats.items()},
                std_rad=(model.log_std[0].exp()*env.scale).detach().tolist(),
                effective_arm_rms_mm=[float((((sd[...,offset:offset+7]*env.scale[offset:offset+7]*lever).square()).sum(-1).mean()).sqrt()*1000)
                                      for offset,lever in zip((0,13),env.levers)],
                gpu_allocated_mb=torch.cuda.memory_allocated()/2**20)
            metrics.update(critic_storage_max_error=baseline_error,gae_value_explained_variance=gae_ev)
            with (args.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(metrics)+'\n')
            for key,value in metrics.items():
                if isinstance(value,(int,float)): writer.add_scalar(key,value,iteration)
            for key in ('terms','term_std','state'):
                for name,value in metrics[key].items(): writer.add_scalar(key+'/'+name,value,iteration)
            atomic_json(args.output/'status.json',metrics)
            if iteration % 10 == 0 or iteration == 1:
                print(f"U{iteration} reward={metrics['reward']:.4f} success={metrics['success_rate']:.3f} "
                    f"progress={metrics['episode_max_progress']:.3f} rightN={metrics['right_bottom_N']:.2f} "
                    f"kl={metrics['kl_max']:.4f} sec={metrics['seconds']:.2f}",flush=True)
            if iteration % args.save_every == 0:
                checkpoint('latest.pt')
                checkpoint(f'model-{iteration}.pt')
                old = sorted(args.output.glob('model-*.pt'),key=lambda p:int(p.stem.split('-')[-1]))
                for path in old[:-3]: path.unlink()
            if args.eval_every and iteration % args.eval_every == 0:
                rng,crng = torch.get_rng_state(),torch.cuda.get_rng_state_all()
                saved_bank = env.bank; env.bank = None
                report = evaluate(env,model,args.seed+100000)
                env.bank = saved_bank; obs = env.reset()
                torch.set_rng_state(rng); torch.cuda.set_rng_state_all(crng)
                atomic_json(args.output/f'eval-{iteration}.json',report)
                # Selection prioritizes genuine successes. Progress breaks ties
                # for diagnosis only; it is never called a successful policy.
                score = (report['success_rate'],report['mean_final_progress'])
                if score > best:
                    best = score; checkpoint('best.pt')
                    atomic_json(args.output/'best.json',dict(iteration=iteration,**report))
                print('EVAL',iteration,json.dumps({k:v for k,v in report.items() if not isinstance(v,list)}),flush=True)
            free,_ = torch.cuda.mem_get_info()
            if free < 2*1024**3:
                print('Own job stopping: less than 2 GiB GPU memory free',flush=True); stop_requested = True
    finally:
        checkpoint('latest.pt'); writer.close()
        atomic_json(args.output/'exit.json',dict(iteration=iteration,samples=total_samples,signal_requested=stop_requested,
                    finished_budget=iteration>=args.updates,elapsed=time.time()-start))


def evaluate(env,model,seed,output=None,video=False,view=0):
    import torch
    import numpy as np
    obs = env.reset(seed)
    if not 0 <= view < env.num_envs: raise ValueError('--video-env is outside the vector batch')
    trace_ids = sorted(set(list(range(min(env.num_envs,7)))+[view]))
    initial_table = env.table.data.root_state_w[trace_ids,:7].clone()
    initial_table[:,:3] -= env.scene.env_origins[trace_ids]
    initial_dr = env.dr[trace_ids].clone()
    alive = torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
    passed = torch.zeros_like(alive); failed = torch.zeros_like(alive)
    max_progress = torch.zeros(env.num_envs,device=env.device)
    max_loaded_progress = torch.zeros_like(max_progress)
    final_edge = torch.zeros_like(max_progress); final_load = torch.zeros_like(max_progress)
    final_progress = torch.zeros_like(max_progress)
    forward_path = torch.zeros_like(max_progress); backward_path = torch.zeros_like(max_progress)
    previous_y = env.box.data.root_pos_w[:,1].clone()
    sum_speed = torch.zeros_like(max_progress); max_speed = torch.zeros_like(max_progress)
    active_steps = torch.zeros_like(max_progress)
    first_rewards,first_values,first_dones,first_active = [],[],[],[]
    trace = []; writer = None
    if video:
        import imageio.v2 as iio
        import omni.replicator.core as rep
        from pxr import UsdGeom,Gf
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for i in range(env.num_envs):
            if i != view: UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
        annotators = []
        origin = env.scene.env_origins[view].cpu().numpy()
        for i,(eye,target) in enumerate([((1.50,-1.60,1.40),(.30,.03,.65)),((1.00,.95,.95),(.30,.03,.63))]):
            path=f'/World/SkillCamera{i}'
            cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(22.)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.005,20.))
            env.sim.set_camera_view(np.asarray(eye)+origin,np.asarray(target)+origin,path)
            product=rep.create.render_product(path,(640,400))
            ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([product]);annotators.append(ann)
        writer = iio.get_writer(str(output/'stage1-policy.mp4'),fps=25,codec='libx264',quality=7,ffmpeg_params=['-threads','1'])
        for _ in range(8): env.sim.render()
    try:
        for step in range(env.max_steps):
            with torch.no_grad():
                action = model.distribution(obs).mean
                critic_value = model.value(obs)
            action[~alive] = env.targets[~alive]/env.scale
            obs,step_reward,done,info = env.step(action,auto_reset=False)
            first_rewards.append(step_reward.detach()); first_values.append(critic_value.detach())
            first_dones.append(done.detach()); first_active.append(alive.clone())
            env.completed.clear()
            s,terms = info['state'],info['terms']
            dy = env.box.data.root_pos_w[:,1]-previous_y
            forward_path += (-dy).clamp_min(0)*alive
            backward_path += dy.clamp_min(0)*alive
            previous_y = env.box.data.root_pos_w[:,1].clone()
            sum_speed += s['speed']*alive; active_steps += alive
            max_speed = torch.maximum(max_speed,s['speed']*alive)
            max_progress = torch.maximum(max_progress,terms['progress']*alive)
            loaded = (s['bottom_load'][:,1]>.1*s['weight'])
            max_loaded_progress = torch.maximum(max_loaded_progress,terms['progress']*alive*loaded)
            ended = done & alive
            passed |= ended & info['success']; failed |= ended & info['failed']
            final_edge[ended] = s['com_edge'][ended]; final_load[ended] = s['bottom_load'][ended,1]
            final_progress[ended] = terms['progress'][ended]
            if output is not None:
                row = dict(t=(step+1)*env.step_dt,alive=alive[trace_ids].tolist(),success=info['success'][trace_ids].tolist(),
                    box=s['pos'][trace_ids].tolist(),quaternion=env.box.data.root_quat_w[trace_ids].tolist(),
                    com_edge=s['com_edge'][trace_ids].tolist(),bottom_load=s['bottom_load'][trace_ids].tolist(),
                    left_push=s['left_push'][trace_ids].tolist(),tilt=s['tilt'][trace_ids].tolist(),speed=s['speed'][trace_ids].tolist(),
                    palm_load=s['palm_load'][trace_ids].tolist(),arm_table_force=s['arm_table_force'][trace_ids].tolist(),
                    body_force=s['body_force'][trace_ids].tolist(),joints=env.robot.data.joint_pos[trace_ids].tolist(),
                    hand_table_force=s['hand_table_force'][trace_ids].tolist(),
                    platform_load=s['platform_load'][trace_ids].tolist(),finger_count=s['finger_count'][trace_ids].tolist(),
                    spin=s['spin'][trace_ids].tolist(),left_gap=s['left_gap'][trace_ids].tolist(),
                    targets=env.targets[trace_ids].tolist())
                row.update(palms=s['palms'][trace_ids].tolist(),reach=s['reach'][trace_ids].tolist(),
                           right_block=s['right_block'][trace_ids].tolist(),
                           terms={k:v[trace_ids].tolist() for k,v in terms.items()})
                trace.append(row)
            if writer and step%2 == 0:
                from PIL import Image,ImageDraw
                env.sim.render()
                frame = Image.new('RGB',(1280,448),'#101820')
                for i,ann in enumerate(annotators):
                    frame.paste(Image.fromarray(np.asarray(ann.get_data())[...,:3]),(640*i,0))
                ImageDraw.Draw(frame).text((12,406),f"Stage1 PPO | t={(step+1)*.02:.2f}s | COM beyond edge {float(s['com_edge'][view])*1000:+.1f}mm | right bottom {float(s['bottom_load'][view,1]):.2f}N | success {bool(passed[view])}",fill='white')
                writer.append_data(np.asarray(frame))
            alive &= ~done
            if not alive.any(): break
    finally:
        if writer: writer.close()
    n = env.num_envs; wins = int(passed.sum()); rate = wins/n; z = 1.96
    mc = torch.zeros(env.num_envs,device=env.device); mc_returns = []
    for step in range(len(first_rewards)-1,-1,-1):
        mc = first_rewards[step]+.995*mc*(~first_dones[step])
        mc_returns.append(mc.clone())
    mc_returns = torch.stack(mc_returns[::-1]); eval_values = torch.stack(first_values)
    eval_mask = torch.stack(first_active)
    mc_ev = float(1.-(mc_returns[eval_mask]-eval_values[eval_mask]).var(unbiased=False)
                  /mc_returns[eval_mask].var(unbiased=False).clamp_min(1e-8))
    lower = (rate+z*z/(2*n)-z*((rate*(1-rate)/n+z*z/(4*n*n))**.5))/(1+z*z/n)
    report = dict(stage=1,seed=seed,denominator=n,successes=wins,success_rate=rate,
        wilson95_lower=lower,failures=int(failed.sum()),fresh_dr=env.bank is None,
        mean_max_progress=float(max_progress.mean()),max_progress=float(max_progress.max()),
        mean_max_loaded_progress=float(max_loaded_progress.mean()),
        mean_final_progress=float(final_progress.mean()),
        mean_forward_path_m=float(forward_path.mean()),mean_backward_path_m=float(backward_path.mean()),
        mean_speed_mps=float((sum_speed/active_steps.clamp_min(1)).mean()),
        max_speed_mps=float(max_speed.max()),
        critic_mc_explained_variance=mc_ev,
        success_mask=passed.tolist(),max_progress_per_env=max_progress.tolist(),
        final_com_beyond_edge_m=final_edge.tolist(),final_right_bottom_N=final_load.tolist(),
        requires_continuous_success_seconds=.30,object_assistance=False)
    if output is not None:
        atomic_json(output/'trace.json',dict(joint_names=env.robot.joint_names,env_ids=trace_ids,
            initial_table_pose=initial_table.tolist(),initial_dr=initial_dr.tolist(),rows=trace))
    return report


if __name__ == '__main__': main()
