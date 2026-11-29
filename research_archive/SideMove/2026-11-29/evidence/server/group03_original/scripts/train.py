"""Train the sole AR5 task. Execute with an Isaac Lab Python environment."""
import argparse
import json
import os
import sys
import time
import signal
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
parser.add_argument('--task', choices=['SmallBoxHolding'], default='SmallBoxHolding')
parser.add_argument('--num-envs',type=int,default=1024)
parser.add_argument('--updates',type=int,default=2000)
parser.add_argument('--horizon',type=int,default=120)
parser.add_argument('--minibatch',type=int,default=8192)
parser.add_argument('--epochs',type=int,default=5)
parser.add_argument('--qualification-updates',type=int,default=0,
                    help='Stop a fresh qualification after N updates without shortening the production schedules')
parser.add_argument('--seed',type=int,default=20261109)
parser.add_argument('--eval-every',type=int,default=25)
parser.add_argument('--log-dir',default='logs/SmallBoxHolding')
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--no-dr',action='store_true')
parser.add_argument('--preview',action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
stop_requested = False
def request_stop(signum, frame):
    global stop_requested
    stop_requested = True
signal.signal(signal.SIGTERM,request_stop)
signal.signal(signal.SIGINT,request_stop)
launcher = AppLauncher(args); app = launcher.app
import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from ar5 import ROOT
from ar5.tasks.small_box_holding import SmallBoxHolding, SmallBoxHoldingCfg, LAYOUT, JOINTS
from ar5.ppo import ActorCritic, PPO, gae
from ar5.curriculum import HoldingCurriculum
from isaaclab.utils.math import quat_apply

def save_atomic(path, value):
    temporary=path.with_suffix('.tmp'); torch.save(value,temporary); temporary.replace(path)

@torch.no_grad()
def evaluate(env, model, seconds, seed):
    rng = (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    previous = env.cfg.required_hold_s
    try:
        env.cfg.required_hold_s = seconds
        obs,_ = env.reset(seed=seed)
        alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device); passed=torch.zeros_like(alive)
        max_hold=torch.zeros(env.num_envs,device=env.device)
        for _ in range(env.max_episode_length):
            action=model.distribution(obs['policy']).mean
            obs,_,done,timeout,_=env.step(action)
            passed |= alive & done
            max_hold=torch.maximum(max_hold,env.hold.float()*env.step_dt*alive)
            max_hold=torch.maximum(max_hold,(alive & done).float()*seconds)
            alive &= ~(done|timeout)
            if not alive.any(): break
        count=int(passed.sum()); n=env.num_envs; p=count/n; z=1.96
        lower=(p+z*z/(2*n)-z*((p*(1-p)/n+z*z/(4*n*n))**.5))/(1+z*z/n)
        return dict(required_hold_s=seconds,seed=seed,successes=count,denominator=n,rate=p,wilson95_lower=lower,max_hold_s=float(max_hold.max()))
    finally:
        env.cfg.required_hold_s=previous
        random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);torch.cuda.set_rng_state_all(rng[3])

def main():
    torch.set_num_threads(6)
    torch.manual_seed(args.seed); np.random.seed(args.seed);random.seed(args.seed)
    cfg=SmallBoxHoldingCfg();cfg.scene.num_envs=args.num_envs;cfg.sim.device=args.device
    cfg.seed=args.seed;cfg.dr_enabled=not args.no_dr
    env=SmallBoxHolding(cfg,render_mode='rgb_array' if args.preview else None)
    out=Path(args.log_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    writer=SummaryWriter(str(out/'tensorboard'))
    course=HoldingCurriculum()
    model=ActorCritic(env.ready/env.scale,torch.tensor(LAYOUT['initial_std'],device=env.device),env.scale).to(env.device)
    ppo=PPO(model,args.updates,args.minibatch,args.epochs)
    manifest=dict(args=vars(args),layout=LAYOUT,physics_dt=env.physics_dt,control_dt=env.step_dt,
        actor_inputs=150,critic_inputs=172,actions=26,robot_dofs=len(env.robot.joint_names),
        fresh_network=True,initial_optimizer_states=len(ppo.optimizer.state),pid=os.getpid(),
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    obs,_=env.reset(seed=args.seed)
    if args.preview:
        import imageio.v3 as iio
        env.render()
        for _ in range(10): env.sim.render()
        iio.imwrite(out/'scene.png',env.render())
    def checkpoint(update):
        return dict(model=model.state_dict(),optimizer=ppo.optimizer.state_dict(),update=update,
            curriculum=course.state_dict(),args=vars(args),manifest=manifest,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            noise_ceiling_factor=model.noise_ceiling_factor)
    save_atomic(out/'initial.pt',checkpoint(0))
    if args.smoke:
        # A fixed repeated action must yield identical absolute joint targets.
        raw=(env.ready/env.scale).repeat(env.num_envs,1)
        max_mimic=0.;max_speed=0.;max_active_speed=0.;max_error=0.;repeat_error=0.
        for step in range(300):
            action=raw+torch.randn_like(raw)*torch.tensor(LAYOUT['initial_std'],device=env.device) if step>=100 else raw
            obs,reward,done,timeout,_=env.step(action)
            if step<100:
                repeat_error=max(repeat_error,float((env.target-env.ready).abs().max()))
            assert torch.isfinite(obs['critic']).all() and torch.isfinite(reward).all()
            max_speed=max(max_speed,float(env.robot.data.joint_vel.abs().max()))
            max_active_speed=max(max_active_speed,float(env.robot.data.joint_vel[:,env.ids].abs().max()))
            max_error=max(max_error,float((env.robot.data.joint_pos[:,env.ids]-env.target).abs().max()))
            for m in JOINTS['mimic_joints']:
                q=env.robot.data.joint_pos;names=env.robot.joint_names
                max_mimic=max(max_mimic,float((q[:,names.index(m['name'])]-m['mult']*q[:,names.index(m['parent'])]-m['offset']).abs().max()))
        untouched=env.robot.data.joint_pos[1:].clone()
        untouched_history=env.pose_history[:,1:].clone()
        env._reset_idx(torch.tensor([0],device=env.device))
        assert torch.equal(env.robot.data.joint_pos[1:],untouched)
        assert torch.equal(env.pose_history[:,1:],untouched_history)
        receipt=dict(finite=True,steps=300,max_mimic_error_rad=max_mimic,max_joint_speed_rad_s=max_speed,
            max_active_speed_rad_s=max_active_speed,partial_reset_isolation=True,
            max_tracking_error_rad=max_error,filters=env.box_contact.data.force_matrix_w.shape,
            state={k:float(v.float().mean()) for k,v in env.state().items()},absolute_target_repeat_error=repeat_error)
        # Deliberately intersect a box with one hand to verify that the
        # filtered matrix measures physical contact, then test table contact.
        env.cfg.dr_enabled=False
        obs,_=env.reset()
        index=torch.tensor([0],device=env.device)
        pose=env.box.data.root_state_w[:1,:7].clone()
        pose[:,:3]=env.robot.data.body_pos_w[:1,env.palm_ids[0]]+quat_apply(
            env.robot.data.body_quat_w[:1,env.palm_ids[0]],pose.new_tensor([[0.,-.025,.075]]))
        env.box.write_root_pose_to_sim(pose,env_ids=index)
        box_force=0.
        for _ in range(10):
            env.step(raw);box_force=max(box_force,float(env.state()['forces'][0,0]))
        env.reset()
        table_pose=env.table.data.root_state_w[:1,:7].clone();table_pose[:,2]=.48
        env.table.write_root_pose_to_sim(table_pose,env_ids=index)
        table_force=0.
        for _ in range(10):
            env.step(raw);table_force=max(table_force,float(env.state()['table_force'][0]))
        receipt.update(box_sensor_test_N=box_force,table_sensor_test_N=table_force)
        (out/'smoke.json').write_text(json.dumps(receipt,indent=2)+'\n');print('SMOKE_COMPLETE',receipt,flush=True)
        assert max_mimic < .015, receipt
        assert repeat_error < 1e-6 and box_force>.2 and table_force>1.,receipt
        return
    best=-1.
    last_update=min(args.updates,args.qualification_updates) if args.qualification_updates else args.updates
    for iteration in range(1,last_update+1):
        begin=time.monotonic(); rows=[]
        with torch.no_grad():
            for _ in range(args.horizon):
                distribution=model.distribution(obs['policy']);action=distribution.sample()
                value=model.value(obs['critic']);logp=distribution.log_prob(action).sum(-1)
                next_obs,reward,done,timeout,_=env.step(action)
                rows.append((obs['policy'],obs['critic'],action,logp,value,reward,done|timeout))
                obs=next_obs
            arrays=[torch.stack([row[k] for row in rows]) for k in range(7)]
            advantage,returns=gae(arrays[5],arrays[4],arrays[6],model.value(obs['critic']),cfg.gamma,.95**(30/50))
            batch=[x.flatten(0,1) for x in arrays[:5]]+[advantage.flatten(),returns.flatten()]
        rollout_s=time.monotonic()-begin
        metrics=ppo.update(batch,iteration)
        samples=iteration*args.horizon*env.num_envs
        finished=env.completed; env.completed=[]
        metrics.update(update=iteration,samples=samples,hold_s=course.seconds,rollout_s=rollout_s,
            update_s=time.monotonic()-begin-rollout_s,completed_episodes=len(finished),
            train_success=sum(x['success'] for x in finished)/len(finished) if finished else None,
            **env.extras.get('metrics',{}))
        if iteration%args.eval_every==0:
            strict=evaluate(env,model,3.,20261114+(iteration//args.eval_every)%3)
            probe=evaluate(env,model,course.seconds,20261124+iteration)
            reason=course.update(probe['rate'],iteration/args.updates)
            metrics.update(strict_evaluation=strict,curriculum_probe=probe,promotion=reason)
            if strict['rate']>best:
                best=strict['rate'];save_atomic(out/'best-strict.pt',checkpoint(iteration))
            env.cfg.required_hold_s=course.seconds
            obs,_=env.reset();env.completed=[]
        if iteration%10==0 or iteration==1: save_atomic(out/'latest.pt',checkpoint(iteration))
        if iteration%100==0: save_atomic(out/f'model_{iteration:04d}.pt',checkpoint(iteration))
        for key,value in metrics.items():
            if isinstance(value,(float,int)):writer.add_scalar(key,value,samples)
        with (out/'metrics.jsonl').open('a') as stream: stream.write(json.dumps(metrics)+'\n')
        (out/'status.json').write_text(json.dumps(metrics,indent=2)+'\n')
        print('TRAIN_UPDATE',json.dumps(metrics),flush=True)
        if stop_requested:
            save_atomic(out/'interrupted.pt',checkpoint(iteration))
            writer.close();return
    if args.qualification_updates:
        save_atomic(out/'qualification.pt',checkpoint(last_update))
        writer.close();return
    save_atomic(out/'final.pt',checkpoint(args.updates))
    final=[evaluate(env,model,3.,seed) for seed in [20261204,20261205,20261206]]
    (out/'final-evaluation.json').write_text(json.dumps(final,indent=2)+'\n')
    writer.close()

if __name__=='__main__':
    try: main()
    except BaseException:
        import traceback
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
