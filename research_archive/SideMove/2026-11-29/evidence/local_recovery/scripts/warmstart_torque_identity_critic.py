"""Fit critics to complete-episode Monte Carlo returns of the frozen BC policy.
Actors, observations, physics, actions and original success gates are unchanged.
"""
import argparse,sys,os,json,time,hashlib,types
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--initializer',type=Path,required=True);p.add_argument('--holding-bank',type=Path,required=True);p.add_argument('--insert-bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=512);p.add_argument('--horizon',type=int,default=800);p.add_argument('--fit-steps',type=int,default=2500)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from align_lift_side_reward import install
 install();torch.set_num_threads(4);torch.manual_seed(271129);parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=parent['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);env=JointEnv(a.num_envs,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));init=torch.load(a.initializer,map_location=env.device,weights_only=False);bundle=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,271129).to(env.device);bundle.load_state_dict(init['model'])
 new_insert=torch.load(a.insert_bank,map_location='cpu',weights_only=False);assert new_insert['physically_validated'] and new_insert['object_write_attempts']==0;actual=new_insert['states'];push=parent['bank']['policy'][1,:int(parent['bank']['policy_count'][1])];assert actual.shape[1]==172;holding_input=torch.load(a.holding_bank,map_location='cpu',weights_only=False);assert holding_input['physically_validated'] and holding_input['object_write_attempts']==0;holding=holding_input['states'];assert len(holding)>=32 and holding.shape[1]==172
 env.banks.stage_probs=types.MethodType(lambda self:torch.tensor([0.,.30,.40,.30]),env.banks);reset_original=env.reset
 def reset(self,seed=None,ids=None,fixed_stage=None):
  if ids is None:ids=torch.arange(self.num_envs,device=self.device)
  reset_original(seed=seed,ids=ids,fixed_stage=fixed_stage)
  for k,source in [(1,push),(2,actual),(3,holding)]:
   chosen=ids[self.stage[ids]==k]
   if len(chosen):
    ix=torch.randint(len(source),(len(chosen),),generator=self.banks.generator);self.restore(source[ix],chosen,torch.full_like(chosen,k),torch.full((len(chosen),),-4),ix,torch.ones(len(chosen),dtype=torch.long))
  return self.observation()
 env.reset=types.MethodType(reset,env)
 original_noise=env.noise_factor
 def noise(self,s=None):
  s=self.state() if s is None else s;factor=original_noise(s);under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1);side=(s['side_support_load']/(.02*s['weight'][:,None])).clamp(0,1).amin(-1);air=(s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1);return torch.where(self.stage==2,1-.7*under*side*air,factor)
 env.noise_factor=types.MethodType(noise,env);obs=env.reset(271129);records=[];began=time.time();actor_before={key:val.clone()for key,val in bundle.state_dict().items()if '.actor.'in key or '.log_std'in key or '.initial_std'in key or '.norm.'in key}
 with torch.no_grad():
  for t in range(a.horizon):
   actions=bundle.act(obs,env.noise_factor(),deterministic=False)[0];next_obs,reward,boundary,info=env.step(actions);records.append((obs, reward, boundary));obs=next_obs
   if t%100==0:print('CRITIC_ROLLOUT',t,'seconds',round(time.time()-began,1),flush=True)
 observations=torch.stack([x[0]for x in records]);rewards=torch.stack([x[1]for x in records]);boundaries=torch.stack([x[2]for x in records]);returns=torch.zeros_like(rewards);valid=torch.zeros_like(boundaries);future=torch.zeros(env.num_envs,device=env.device);seen=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
 for t in reversed(range(a.horizon)):
  future=rewards[t]+cfg['gamma']*future*(~boundaries[t]);seen|=boundaries[t];returns[t]=future;valid[t]=seen
 stage=observations[:,:,-4:].argmax(-1);env_id=torch.arange(env.num_envs,device=env.device)[None].expand(valid.shape);metrics=[]
 for k in [1,2,3]:
  mask=valid&(stage==k);x=observations[mask];y=returns[mask];families=env_id[mask];train=families%10!=0;validation=~train;policy=bundle.policies[k]
  with torch.no_grad():policy.value_mean.copy_(y[train].mean());policy.value_scale.copy_(y[train].std().clamp_min(.5))
  target=(y-policy.value_mean)/policy.value_scale;optimizer=torch.optim.Adam(policy.critic.parameters(),lr=3e-4,eps=1e-8);tr=train.nonzero().flatten();va=validation.nonzero().flatten();best=float('inf');beststate=None
  for step in range(a.fit_steps):
   ix=tr[torch.randint(len(tr),(min(4096,len(tr)),),device=env.device)];prediction=policy.critic(policy.norm(x[ix])).squeeze(-1);loss=(prediction-target[ix]).square().mean();optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),1.);optimizer.step()
   if step%250==0 or step==a.fit_steps-1:
    with torch.no_grad():
     error=(policy.value(x[va])-y[va]);rmse=float(error.square().mean().sqrt());row=dict(stage=k,step=step,validation_return_rmse=rmse,return_mean=float(y.mean()),return_std=float(y.std()),frames=len(y),seconds=time.time()-began);metrics.append(row);print('MC_CRITIC',json.dumps(row),flush=True)
     if rmse<best:best=rmse;beststate={key:v.clone()for key,v in policy.critic.state_dict().items()}
  policy.critic.load_state_dict(beststate)
 assert all(torch.equal(bundle.state_dict()[key],value)for key,value in actor_before.items()),'Actor or normalization changed during critic-only initialization'
 manifest=dict(init['manifest']);manifest.update(critic_warmstart='Complete private-episode Monte Carlo returns, gamma original; tail episodes without observed boundary excluded; validation split by environment ID',critic_actor_and_normalization_bitwise_unchanged=True,critic_rollout_horizon=a.horizon,critic_rollout_envs=a.num_envs,critic_source_initializer_sha256=hashlib.sha256(a.initializer.read_bytes()).hexdigest(),critic_rewards='Lift side-aligned shaping, other rewards original',critic_fit_metrics=metrics)
 torch.save(dict(model=bundle.state_dict(),manifest=manifest,parent_iteration=parent['iteration']),a.output/'initialized-with-critic.pt');torch.save(dict(obs=observations[valid].cpu(),returns=returns[valid].cpu(),env_id=env_id[valid].cpu()),a.output/'complete-mc-returns.pt');(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2));(a.output/'protocol.json').write_text(json.dumps(manifest,indent=2));print('CRITIC_WARMSTART_SAVED',flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
