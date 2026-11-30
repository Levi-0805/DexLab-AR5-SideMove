"""Four-private-policy PPO fork with branch-preserving incremental arm actions."""
import argparse,os,sys,json,time,hashlib,signal,types
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',choices=['Ultra','torque'],default='Ultra');p.add_argument('--num-envs',type=int,default=1024);p.add_argument('--updates',type=int,default=300);p.add_argument('--eval-every',type=int,default=25);p.add_argument('--seed',type=int,default=20261127);p.add_argument('--resume',type=Path);p.add_argument('--check-only',action='store_true')
p.add_argument('--initial-eval',action='store_true')
p.add_argument('--support-tcp',type=Path)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True)
if a.profile=='torque':os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from predicate_monitor import evaluate
 from recovery_interventions import apply
 import cartesian_increment
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=dict(parent['manifest']['config']);cfg.update(minibatch=2048,epochs=3,actor_lr=1e-5,actor_lr_by_stage=[1e-5]*4,min_actor_lr_by_stage=[2e-6]*4)
 payload,receipt=runner.load_banks(a.root/cfg['bank_path'])
 if a.profile=='Ultra':env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 else:env=JointEnv(a.num_envs,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups'],seed=a.seed),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 first_new=2 if a.profile=='Ultra' else 1;new_stages=tuple(range(first_new,4))
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,a.seed).to(env.device)
 for k in range(first_new):
  prefix=f'policies.{k}.';b.policies[k].load_state_dict({key[len(prefix):]:v for key,v in parent['model'].items() if key.startswith(prefix)})
 ppo=IndependentPPO(b,cfg);start=0
 if a.resume:
  saved=torch.load(a.resume,map_location=env.device,weights_only=False);b.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo']);start=saved['recovery_update']
  if 'bank'in saved:env.banks.load_state_dict(saved['bank'])
 apply(env,repair_insert=a.profile=='torque',repair_lift=True,contact_noise=.3,dwell_potential=2.)
 tcp=json.loads(a.support_tcp.read_text()) if a.support_tcp else None
 cartesian_increment.install(env,new_stages,[row['nominal_local_m'] for row in tcp['offsets']] if tcp else None)
 env.banks.stage_probs=types.MethodType(lambda self:torch.tensor([.1,.1,.45,.35] if a.profile=='Ultra' else [.1,.4,.3,.2]),env.banks)
 actual=parent['bank']['policy'][first_new,:int(parent['bank']['policy_count'][first_new])].clone();assert len(actual)
 def reset(self,seed=None,ids=None,fixed_stage=None):
  if ids is None:ids=torch.arange(self.num_envs,device=self.device)
  if seed is not None:torch.manual_seed(seed);self.banks.generator.manual_seed(seed)
  states,stage,source,index,group=self.banks.sample(len(ids),fixed_stage)
  selected=((stage==first_new)&(torch.rand(len(ids),generator=self.banks.generator)<.5)).nonzero().flatten()
  ix=torch.randint(len(actual),(len(selected),),generator=self.banks.generator)
  states[selected]=actual[ix];source[selected]=-4;index[selected]=ix;group[selected]=1
  self.restore(states,ids,stage.to(self.device),source,index,group);return self.observation()
 env.reset=types.MethodType(reset,env);obs=env.reset(a.seed)
 priors=[]
 if not a.resume:
  for k in new_stages:
   b.policies[k].norm.update(obs[obs[:,-4:].argmax(-1)==k,:-4]);priors.append(cartesian_increment.initialize(b.policies[k],k))
 if a.resume and 'rng'in saved:
  torch.set_rng_state(saved['rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
 manifest=dict(parent_iteration=parent['iteration'],parent_checkpoint_sha256=hashlib.sha256((a.root/'frozen/latest.pt').read_bytes()).hexdigest(),profile=a.profile,config=cfg,seed=a.seed,bank_sha256=receipt['bank_sha256'],fresh_stages=list(new_stages),retained_stages=list(range(first_new)),stage_indices_zero_based=True,priors=priors,action_mapping='New stages: bounded Cartesian velocity and hand joint rates, integrated from measured motor target; old stages retain absolute joint actions',physical_gates_unchanged=True,physics_unchanged=True,original_initial_states_unchanged=True,actual_predecessor_replay_fraction=.5,actual_predecessor_states=len(actual))
 if tcp:manifest.update(nominal_support_tcp=tcp,support_tcp_sha256=hashlib.sha256(a.support_tcp.read_bytes()).hexdigest())
 for name in ['train_incremental_recovery.py','recovery_interventions.py','cartesian_increment.py','predicate_monitor.py']:
  path=Path(__file__).with_name(name);manifest.setdefault('research_source_sha256',{})[name]=hashlib.sha256(path.read_bytes()).hexdigest();(a.output/name).write_text(path.read_text())
 (a.output/'protocol.json').write_text(json.dumps(manifest,indent=2))
 stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
 iteration=start
 def checkpoint():return dict(model=b.state_dict(),ppo=ppo.state_dict(),bank=env.banks.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),recovery_update=iteration,manifest=manifest)
 runner.save(a.output/'initial.pt',checkpoint())
 if a.check_only or a.initial_eval:
  report,obs=evaluate(env,b,payload,cfg['seed']+200000,chain=True,output=a.output/'initial-diagnostics');(a.output/'initial-chain.json').write_text(json.dumps(report,indent=2));print('INITIAL_CHAIN',json.dumps(report),flush=True)
  if a.check_only:sys.stdout.flush();os._exit(0)
 began=time.time();log=(a.output/'metrics.jsonl').open('a',buffering=1)
 for iteration in range(start+1,a.updates+1):
  t=time.time();obs,batch,terms,info,error=runner.collect(env,b,ppo,obs,64);selected=batch['obs'][:,-4:].argmax(-1)>=first_new
  stats=ppo.update({k:v[selected] for k,v in batch.items()});ended=env.completed;env.completed=[]
  counts={k:dict(episodes=sum(int((e['stage']==k).sum()) for e in ended),successes=sum(int((e['success']&(e['stage']==k)).sum()) for e in ended)) for k in range(4)}
  row=dict(update=iteration,seconds=time.time()-began,update_seconds=time.time()-t,ended=counts,stats=stats);log.write(json.dumps(row)+'\n');print('INCREMENTAL_PPO',iteration,json.dumps(counts),'sec',round(row['update_seconds'],1),flush=True)
  if iteration%10==0 or stop[0] or iteration==a.updates:runner.save(a.output/'latest.pt',checkpoint())
  if iteration%a.eval_every==0 or iteration==a.updates:
   report,obs=evaluate(env,b,payload,cfg['seed']+200000,chain=True,output=a.output/f'chain-diagnostics-{iteration}');(a.output/f'chain-{iteration}.json').write_text(json.dumps(report,indent=2));print('FULL_CHAIN',iteration,json.dumps(report),flush=True)
   report,obs=evaluate(env,b,payload,cfg['seed']+100000,chain=False);(a.output/f'skills-{iteration}.json').write_text(json.dumps(report,indent=2));print('SKILLS',iteration,json.dumps(report),flush=True)
   runner.save(a.output/f'model-{iteration}.pt',checkpoint())
  if stop[0] or (a.output/'STOP').exists():runner.save(a.output/'latest.pt',checkpoint());print('GRACEFUL_STOP',iteration,flush=True);break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
