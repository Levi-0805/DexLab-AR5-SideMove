"""PPO after branch-continuous supervised initialization; original physics/gates.
Retains all four private MLPs, 193 observations and absolute joint actions.
"""
import argparse,sys,os,json,time,types,signal,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--initializer',type=Path,required=True);p.add_argument('--physical-search',type=Path,required=True);p.add_argument('--insert-bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=2048);p.add_argument('--updates',type=int,default=150);p.add_argument('--eval-every',type=int,default=10);p.add_argument('--seed',type=int,default=20261127);p.add_argument('--resume',type=Path);p.add_argument('--align-lift-reward',action='store_true');p.add_argument('--minibatch',type=int,default=2048);p.add_argument('--iteration-base',type=int,default=0);p.add_argument('--historical-samples',type=int,default=0);p.add_argument('--holding-bank',type=Path);p.add_argument('--migration-receipt',type=Path);p.add_argument('--initial-eval-only',action='store_true')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from predicate_monitor_detailed import evaluate
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from motor_identity_init import protect
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 if a.align_lift_reward:
  from align_lift_side_reward import install
  install()
 parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=dict(parent['manifest']['config']);cfg.update(num_envs=a.num_envs,updates=a.updates,minibatch=a.minibatch,epochs=3,actor_lr=3e-6,actor_lr_by_stage=[3e-6]*4,min_actor_lr_by_stage=[1e-8]*4,target_kl=.02)
 payload,receipt=runner.load_banks(a.root/cfg['bank_path']);env=JointEnv(a.num_envs,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'));initializer=torch.load(a.initializer,map_location='cpu',weights_only=False)
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,a.seed).to(env.device);b.load_state_dict(initializer['model']);handles=[]
 for k in [1,2,3]:handles+=protect(b.policies[k])
 ppo=IndependentPPO(b,cfg);start=0;ids=torch.arange(env.num_envs,device=env.device)
 if a.holding_bank:
  bank_input=torch.load(a.holding_bank,map_location='cpu',weights_only=False);holding=bank_input['states'];lineage=bank_input['source'];attempted=[]
  assert bank_input.get('object_write_attempts')==0 and '150'in bank_input.get('qualification','') and len(holding)>=32
  assert holding.shape[1]==172 and torch.isfinite(holding).all()
  print('REUSING_ORIGINAL_QUALIFIED_HOLDING',len(holding),flush=True)
 else:
  # Only strict original Hold winners supply a candidate holding curriculum.
  pieces=[];lineage=[]
  for path in sorted(a.physical_search.glob('iteration-*.pt')):
   data=torch.load(path,map_location='cpu',weights_only=False);kept=0
   for row in data['captured_lift_states']:
    selected=data['hold'][row['indices']];pieces.append(row['states'][selected]);kept+=int(selected.sum())
   lineage.append(dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),strict_hold_winners=kept))
  holding=torch.cat(pieces);assert len(holding)>=32
  # Replay each candidate for another full ORIGINAL3s holding window.
  sample=torch.randperm(len(holding))[:min(len(holding),env.num_envs)];repeat=torch.arange(env.num_envs)%len(sample);env.restore(holding[sample[repeat]],ids,torch.full_like(ids,3));original,attempted=guards(env);good=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
  for t in range(150):
   _,success,failed,timeout,info=env.advance(env.base.targets/env.scale[env.stage]);good &= ~failed
  good &= success;qualified=(good&(ids<len(sample))).nonzero().flatten();holding=capture(env.base,qualified);unguard(env,original);assert len(holding)>=32,('Insufficient requalified Holding states',len(holding))
  torch.save(dict(states=holding,source=lineage,qualification='Additional150ticks original Hold window; no object aid',object_write_attempts=len(attempted)),a.output/'qualified-holding-bank.pt');print('REQUALIFIED_HOLDING',len(holding),flush=True)
 insert_input=torch.load(a.insert_bank,map_location='cpu',weights_only=False);assert insert_input['physically_validated'] and insert_input['object_write_attempts']==0;actual=insert_input['states'];push=parent['bank']['policy'][1,:int(parent['bank']['policy_count'][1])];assert len(actual)>=32 and actual.shape[1]==172 and len(push)
 env.banks.stage_probs=types.MethodType(lambda self:torch.tensor([.1,.3,.35,.25]),env.banks)
 original_reset=env.reset
 def reset(self,seed=None,ids=None,fixed_stage=None):
  if ids is None:ids=torch.arange(self.num_envs,device=self.device)
  original_reset(seed=seed,ids=ids,fixed_stage=fixed_stage)
  for k,source in [(1,push),(2,actual),(3,holding)]:
   chosen=ids[self.stage[ids]==k]
   if len(chosen):
    ix=torch.randint(len(source),(len(chosen),),generator=self.banks.generator);self.restore(source[ix],chosen,torch.full_like(chosen,k),torch.full((len(chosen),),-4),ix,torch.ones(len(chosen),dtype=torch.long))
  return self.observation()
 env.reset=types.MethodType(reset,env)
 # Keep nonzero stochastic exploration; scale it down ONLY while
 # original bilateral support and airborne contact are already established.
 original_noise=env.noise_factor
 def noise(self,s=None):
  s=self.state() if s is None else s;factor=original_noise(s);under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1);side=(s['side_support_load']/(.02*s['weight'][:,None])).clamp(0,1).amin(-1);air=(s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1);return torch.where(self.stage==2,1-.7*under*side*air,factor)
 env.noise_factor=types.MethodType(noise,env)
 if a.resume:
  saved=torch.load(a.resume,map_location=env.device,weights_only=False)
  assert saved['manifest']['profile']=='torque' and saved['manifest']['physical_gates_unchanged'] and saved['manifest']['physics_unchanged']
  assert a.migration_receipt is not None,'Explicit source/config migration receipt required for this deployment runner'
  migration=json.loads(a.migration_receipt.read_text());assert migration['policy_sha256']==hashlib.sha256(a.resume.read_bytes()).hexdigest();assert migration['frozen_parent_sha256']==hashlib.sha256((a.root/'frozen/latest.pt').read_bytes()).hexdigest()
  assert migration['local_verification_qualified'] is True
  assert migration['insert_bank_sha256']==hashlib.sha256(a.insert_bank.read_bytes()).hexdigest()
  if a.holding_bank:assert migration['qualified_holding_bank_sha256']==hashlib.sha256(a.holding_bank.read_bytes()).hexdigest()
  b.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo']);env.banks.load_state_dict(saved['bank']);start=saved['recovery_update']
 obs=env.reset(a.seed)
 if a.resume:
  torch.set_rng_state(saved['rng'].cpu());torch.cuda.set_rng_state_all([value.cpu()for value in saved['cuda_rng']]);env.banks.generator.set_state(saved['bank']['generator_state'].cpu())
 recovery_samples=int(saved.get('recovery_samples',start*saved['manifest']['num_envs']*saved['manifest']['rollout_horizon']))if a.resume else 0
 manifest=dict(kind='Four-private-policy PPO after supervised branch-compatible initialization',profile='torque',num_envs=a.num_envs,rollout_horizon=64,parent_iteration=parent['iteration'],iteration_base=a.iteration_base,target_global_iteration=a.iteration_base+a.updates,migration_receipt=str(a.migration_receipt)if a.migration_receipt else None,initializer_sha256=hashlib.sha256(a.initializer.read_bytes()).hexdigest(),initializer_manifest=initializer['manifest'],config=cfg,observation_dim=193,actions=26,inference_architecture_unchanged=True,absolute_action_semantics_unchanged=True,physical_gates_unchanged=True,physics_unchanged=True,original_rewards_unchanged=not a.align_lift_reward,lift_reward_side_alignment=a.align_lift_reward,retained_stages=[0],trained_stages=[1,2,3],original_Push_initial_bank_preserved=True,Ultra_40percent_curriculum=False,training_predecessor_replay_fraction=1.,actual_Insert_endpoints=len(actual),actual_Push_endpoints=len(push),insert_bank_sha256=hashlib.sha256(a.insert_bank.read_bytes()).hexdigest(),holding_requalified_states=len(holding),holding_bank_input=str(a.holding_bank)if a.holding_bank else None,holding_bank_input_sha256=hashlib.sha256(a.holding_bank.read_bytes()).hexdigest()if a.holding_bank else None,holding_lineage=lineage,holding_qualification_object_write_attempts=len(attempted),contact_noise_minimum=.3)
 for name in [Path(__file__).name,'motor_identity_init.py','predicate_monitor_detailed.py','align_lift_side_reward.py']:
  path=Path(__file__).with_name(name);manifest.setdefault('research_source_sha256',{})[name]=hashlib.sha256(path.read_bytes()).hexdigest();(a.output/name).write_text(path.read_text())
 from contact_readback_provenance import provenance
 manifest['contact_readback_adapter']=provenance(a.root)
 (a.output/'protocol.json').write_text(json.dumps(manifest,indent=2));stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True));iteration=start
 def checkpoint():return dict(model=b.state_dict(),ppo=ppo.state_dict(),bank=env.banks.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),recovery_update=iteration,recovery_samples=recovery_samples,iteration=a.iteration_base+iteration,samples=a.historical_samples+recovery_samples,manifest=manifest)
 runner.save(a.output/'initial.pt',checkpoint())
 if a.initial_eval_only:
  report,_=evaluate(env,b,payload,cfg['seed']+200000,chain=True,output=a.output/'startup-chain-diagnostics');(a.output/'startup-chain.json').write_text(json.dumps(report,indent=2));print('SERVER_PREFLIGHT_CHAIN',json.dumps(report),flush=True);os._exit(0)
 began=time.time();log=(a.output/'metrics.jsonl').open('a',buffering=1)
 for iteration in range(start+1,a.updates+1):
  t=time.time();obs,batch,terms,info,error=runner.collect(env,b,ppo,obs,64);recovery_samples+=env.num_envs*64;selected=batch['obs'][:,-4:].argmax(-1)>=1;stats=ppo.update({k:v[selected]for k,v in batch.items()});ended=env.completed;env.completed=[];counts={k:dict(episodes=sum(int((e['stage']==k).sum())for e in ended),successes=sum(int((e['success']&(e['stage']==k)).sum())for e in ended))for k in range(4)};row=dict(update=iteration,global_iteration=a.iteration_base+iteration,global_samples=a.historical_samples+recovery_samples,gpu_free_gb=torch.cuda.mem_get_info()[0]/1024**3,seconds=time.time()-began,update_seconds=time.time()-t,ended=counts,stats=stats,full_chain_training_attempts=env.chain_attempts,full_chain_training_successes=env.chain_successes);log.write(json.dumps(row)+'\n');print('IDENTITY_PPO',iteration,json.dumps(counts),'seconds',round(row['update_seconds'],1),flush=True)
  if iteration%5==0 or stop[0] or iteration==a.updates:runner.save(a.output/'latest.pt',checkpoint())
  if iteration%a.eval_every==0 or iteration==a.updates:
   report,obs=evaluate(env,b,payload,cfg['seed']+200000,chain=True,output=a.output/f'chain-diagnostics-{iteration}');(a.output/f'chain-{iteration}.json').write_text(json.dumps(report,indent=2));print('FULL_CHAIN',iteration,json.dumps(report),flush=True);runner.save(a.output/f'model-{iteration}.pt',checkpoint())
  if stop[0] or (a.output/'STOP').exists() or row['gpu_free_gb']<cfg.get('min_free_gpu_gb',2.):runner.save(a.output/'latest.pt',checkpoint());print('GRACEFUL_STOP',iteration,flush=True);break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
