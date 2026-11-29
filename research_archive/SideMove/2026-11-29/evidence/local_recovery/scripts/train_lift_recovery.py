"""Local, isolated Lift-only PPO recovery. Never relax physical success gates."""
import argparse, json, os, sys, time, types, hashlib, signal
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=256);p.add_argument('--updates',type=int,default=300);p.add_argument('--seed',type=int,default=20261127)
p.add_argument('--resume',type=Path);p.add_argument('--reward',choices=['baseline','bilateral'],default='bilateral')
p.add_argument('--curriculum',action='store_true')
p.add_argument('--warm-start-hold',action='store_true')
p.add_argument('--dwell-potential',type=float,default=0.)
p.add_argument('--contact-noise',type=float,default=1.,help='Nonzero exploration factor at a well-supported Lift grasp')
p.add_argument('--handoff-mix',type=float,default=0.)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True)
app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import setup_environment,load_banks,collect,save
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from ar5.tasks.side_move.joint.evaluation import evaluate
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=dict(ck['manifest']['config'])
 cfg.update(num_envs=a.num_envs,minibatch=2048,epochs=3,actor_lr=1e-5,actor_lr_by_stage=[1e-5]*4,min_actor_lr_by_stage=[2e-6]*4)
 payload,_=load_banks(a.root/cfg['bank_path']);env,payload,_=setup_environment(cfg,payload,a.num_envs,a.device)
 bundle=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
 bundle.load_state_dict(ck['model'])
 if a.warm_start_hold:
  bundle.policies[2].load_state_dict(bundle.policies[3].state_dict())
  with torch.no_grad():
   policy=bundle.policies[2]
   for net in (policy.actor,policy.critic):net[0].bias.add_(net[0].weight[:,-1]-net[0].weight[:,-2])
   ratio=env.scale[3]/env.scale[2];policy.actor[-1].weight.mul_(ratio[:,None]);policy.actor[-1].bias.mul_(ratio)
   policy.log_std.add_(ratio.log());policy.initial_std.mul_(ratio)
 with torch.no_grad():
  policy=bundle.policies[2]
  if not a.warm_start_hold:
   for sl in (slice(0,7),slice(13,20)):policy.log_std[sl].copy_(torch.maximum(policy.log_std[sl],policy.initial_std[sl].log()))
 ppo=IndependentPPO(bundle,cfg);start_update=0
 if a.resume:
  old=torch.load(a.resume,map_location=env.device,weights_only=False);bundle.load_state_dict(old['model']);ppo.load_state_dict(old['ppo']);start_update=old['recovery_update']
  if 'bank' in old:env.banks.load_state_dict(old['bank'])
 original_noise=env.noise_factor
 if a.contact_noise!=1.:
  assert 0.<a.contact_noise<=1.
  def contact_noise(self,s=None):
   s=self.state() if s is None else s
   factor=original_noise(s)
   under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1)
   side=(s['side_support_load']/(.02*s['weight'][:,None])).clamp(0,1).amin(-1)
   air=(s['clearance']/.035).clamp(0,1)*(1.-s['platform_load']/s['weight']).clamp(0,1)
   return torch.where(self.stage==2,1.-(1.-a.contact_noise)*under*side*air,factor)
  env.noise_factor=types.MethodType(contact_noise,env)
 original_step=env.step
 episodes=[]
 cohort_episodes={'easy':[],'original':[]}
 curriculum_fraction=.90 if a.curriculum else 0.
 assert 0.<=a.handoff_mix<=1. and not (a.curriculum and a.handoff_mix)
 actual_handoffs=ck['bank']['policy'][2,:int(ck['bank']['policy_count'][2])].clone()
 if a.handoff_mix:assert len(actual_handoffs)>0
 original_reset=env.reset
 def reset_lift(ids=None,seed=None):
  if ids is None:ids=torch.arange(env.num_envs,device=env.device)
  if seed is not None:torch.manual_seed(seed);env.banks.generator.manual_seed(seed)
  states,stages,source,index,group=env.banks.sample(len(ids),fixed_stage=2)
  if a.handoff_mix:
   chosen=(torch.rand(len(ids),generator=env.banks.generator)<a.handoff_mix).nonzero().flatten()
   ix=torch.randint(len(actual_handoffs),(len(chosen),),generator=env.banks.generator)
   states[chosen]=actual_handoffs[ix];source[chosen]=-4;index[chosen]=ix;group[chosen]=1
  if curriculum_fraction:
   chosen=(torch.rand(len(ids),generator=env.banks.generator)<curriculum_fraction).nonzero().flatten()
   if len(chosen):
    bank=env.banks
    ix=torch.randint(payload['seeds'].shape[1],(len(chosen),),generator=bank.generator)
    states[chosen]=payload['seeds'][3,ix];source[chosen]=-3;index[chosen]=ix;group[chosen]=payload['groups'][3,ix]
  env.restore(states,ids,stages.to(env.device),source,index,group)
  return env.observation()
 def recovery_step(self,actions,with_noise_factor=False):
  previous_phi=a.dwell_potential*(self.base.dwell.float()/25.).clamp(0,1)
  reward,success,failed,timeout,info=self.advance(actions);s=info['state']
  if a.reward=='bilateral':
   w=s['weight'][:,None];side=(s['side_support_load']/(.03*w)).clamp(0,1)
   bilateral=side.amin(-1)
   near=torch.exp(-s['reach']/.020).amin(-1)
   under=(s['bottom_load']/(.35*w)).clamp(0,1).amin(-1)
   height=(1.-(s['clearance']-.09).abs()/.18).clamp(0,1)
   safe=((s['body_force']<2)&(s['arm_table_force']<2)).float()
   # Keep a nonzero height gradient before contact; explicitly value the
   # weakest accepted side, consistently with the unchanged thumb-or-palm gate.
   reward=reward-.050*height*(1.-bilateral)*safe+.10*bilateral*under*safe+.060*near*under*safe
  boundary=success|failed|timeout;ended=boundary.nonzero().flatten()
  if a.dwell_potential:
   next_phi=a.dwell_potential*(self.base.dwell.float()/25.).clamp(0,1)
   next_phi=torch.where(boundary,0.,next_phi)
   reward=reward+cfg['gamma']*next_phi-previous_phi
  if len(ended):
   flags=(success[ended]&~failed[ended]).detach().cpu()
   easy=(self.bank_source[ended]==-3).detach().cpu()
   episodes.extend(flags.tolist())
   handoff=(self.bank_source[ended]==-4).detach().cpu()
   for name,mask in [('easy',easy),('original',~easy&~handoff),('handoff',handoff)]:cohort_episodes.setdefault(name,[]).extend(flags[mask].tolist())
   reset_lift(ids=ended)
  info['next_noise_factor']=self.noise_factor()
  return self.observation(),reward,boundary,info
 env.step=types.MethodType(recovery_step,env)
 obs=reset_lift(seed=None if a.resume else a.seed)
 if a.resume and 'rng' in old:
  torch.set_rng_state(old['rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in old['cuda_rng']])
 manifest=dict(parent_iteration=ck['iteration'],parent_checkpoint_sha256=hashlib.sha256((a.root/'frozen/latest.pt').read_bytes()).hexdigest(),config=cfg,seed=a.seed,reward=a.reward,curriculum=a.curriculum,warm_start_hold=a.warm_start_hold,dwell_potential=a.dwell_potential,contact_noise=a.contact_noise,resume=str(a.resume) if a.resume else None,original_success_gate=True,original_dwell_steps=25,original_physics=True,mode='Lift-only PPO; other policies unchanged; explicit initialization, optimizer state and curriculum recorded')
 if a.resume:manifest['resume_sha256']=hashlib.sha256(a.resume.read_bytes()).hexdigest()
 manifest.update(handoff_mix=a.handoff_mix,actual_predecessor_states=len(actual_handoffs),actual_predecessor_tensor_sha256=hashlib.sha256(actual_handoffs.numpy().tobytes()).hexdigest())
 manifest['research_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 (a.output/f'used-script-from-update-{start_update}.py').write_text(Path(__file__).read_text())
 (a.output/'protocol.json').write_text(json.dumps(manifest,indent=2))
 started=time.time();log=(a.output/'metrics.jsonl').open('a',buffering=1)
 stopping=[False]
 signal.signal(signal.SIGTERM,lambda *_:stopping.__setitem__(0,True))
 signal.signal(signal.SIGINT,lambda *_:stopping.__setitem__(0,True))
 def checkpoint():
  return dict(model=bundle.state_dict(),ppo=ppo.state_dict(),bank=env.banks.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),recovery_update=iteration,manifest=manifest)
 for iteration in range(start_update+1,a.updates+1):
  if a.curriculum:curriculum_fraction=max(0.,.90*(1.-max(0,iteration-50)/200.))
  t=time.time();obs,batch,terms,info,error=collect(env,bundle,ppo,obs,64);stats=ppo.update(batch)
  row=dict(update=iteration,seconds=time.time()-started,update_seconds=time.time()-t,episode_count=len(episodes),recent_success_rate=sum(episodes[-256:])/max(1,len(episodes[-256:])),raw_reward=float(batch['raw_reward'].mean()),curriculum_fraction=curriculum_fraction,cohorts={k:dict(episodes=len(v),successes=sum(v),recent_rate=sum(v[-256:])/max(1,len(v[-256:]))) for k,v in cohort_episodes.items()},stats=stats)
  log.write(json.dumps(row)+'\n');print('RECOVERY',iteration,'reward',round(row['raw_reward'],4),'recent',round(row['recent_success_rate'],3),'actor_steps',stats[2]['actor_steps'],'sec',round(row['update_seconds'],1),flush=True)
  if iteration%10==0 or iteration==a.updates:
   save(a.output/'latest.pt',checkpoint())
  if iteration%25==0 or iteration==a.updates:
   # Development diagnostic only. Final confirmation must use untouched starts.
   report,obs=evaluate(env,bundle,payload,cfg['seed']+100000)
   (a.output/f'eval-{iteration}.json').write_text(json.dumps(report,indent=2));print('DEVELOPMENT_EVAL',iteration,json.dumps(report),flush=True)
   save(a.output/f'model-{iteration}.pt',checkpoint())
  if stopping[0] or (a.output/'STOP').exists():
   save(a.output/'latest.pt',checkpoint());print('GRACEFUL_STOP',iteration,flush=True);break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
