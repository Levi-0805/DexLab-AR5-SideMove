"""Isolated two-skill recovery with genuine predecessor endpoint replay."""
import argparse,os,sys,json,time,types,hashlib,signal
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',choices=['torque','Ultra'],default='torque');p.add_argument('--num-envs',type=int,default=256);p.add_argument('--updates',type=int,default=300);p.add_argument('--handoff-mix',type=float,default=.5);p.add_argument('--seed',type=int,default=20261127);p.add_argument('--resume',type=Path)
p.add_argument('--minibatch',type=int,default=2048)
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
 from ar5.tasks.side_move.joint.evaluation import evaluate
 from recovery_interventions import apply
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=dict(ck['manifest']['config'])
 cfg.update(minibatch=a.minibatch,epochs=3,actor_lr=1e-5,actor_lr_by_stage=[1e-5]*4,min_actor_lr_by_stage=[2e-6]*4)
 payload,_=runner.load_banks(a.root/cfg['bank_path'])
 if a.profile=='Ultra':env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 else:
  bank=ResetBank(payload['seeds'],payload['groups'],seed=a.seed)
  env=JointEnv(a.num_envs,a.device,cfg['seed'],bank,holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);b.load_state_dict(ck['model'])
 for k in (1,2):
  pol=b.policies[k]
  with torch.no_grad():
   for sl in (slice(0,7),slice(13,20)):pol.log_std[sl].copy_(torch.maximum(pol.log_std[sl],pol.initial_std[sl].log()))
 ppo=IndependentPPO(b,cfg);start=0
 if a.resume:
  saved=torch.load(a.resume,map_location=env.device,weights_only=False);b.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo']);start=saved['recovery_update']
  if 'bank' in saved:env.banks.load_state_dict(saved['bank'])
 apply(env,repair_insert=True,repair_lift=True,contact_noise=.3,dwell_potential=2.)
 actual=ck['bank']['policy'][1,:int(ck['bank']['policy_count'][1])].clone()
 assert len(actual)>0
 def reset(self,seed=None,ids=None,fixed_stage=None):
  if ids is None:ids=torch.arange(self.num_envs,device=self.device)
  if seed is not None:torch.manual_seed(seed);self.banks.generator.manual_seed(seed)
  count=len(ids);stages=torch.randint(1,3,(count,),generator=self.banks.generator)
  states=torch.empty(count,payload['seeds'].shape[-1]);source=torch.zeros(count,dtype=torch.long);index=source.clone();group=source.clone()
  for k in (1,2):
   selected=(stages==k).nonzero().flatten()
   if not len(selected):continue
   batch=self.banks.sample(len(selected),fixed_stage=k)
   for out,value in zip((states,stages,source,index,group),batch):out[selected]=value
   if k==1:
    chosen=selected[torch.rand(len(selected),generator=self.banks.generator)<a.handoff_mix]
    ix=torch.randint(len(actual),(len(chosen),),generator=self.banks.generator)
    states[chosen]=actual[ix];source[chosen]=-4;index[chosen]=ix;group[chosen]=1
  self.restore(states,ids,stages.to(self.device),source,index,group)
  return self.observation()
 env.reset=types.MethodType(reset,env);obs=env.reset(a.seed)
 if a.resume and 'rng' in saved:
  torch.set_rng_state(saved['rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
 manifest=dict(parent_iteration=ck['iteration'],parent_checkpoint_sha256=hashlib.sha256((a.root/'frozen/latest.pt').read_bytes()).hexdigest(),profile=a.profile,config=cfg,seed=a.seed,trained_stages=[1,2],frozen_stages=[0,3],real_predecessor_states=len(actual),handoff_mix=a.handoff_mix,physical_gates_unchanged=True,physics_unchanged=True)
 for name in ['train_joint_recovery.py','recovery_interventions.py']:
  path=Path(__file__).with_name(name);manifest.setdefault('research_source_sha256',{})[name]=hashlib.sha256(path.read_bytes()).hexdigest();(a.output/name).write_text(path.read_text())
 (a.output/'protocol.json').write_text(json.dumps(manifest,indent=2))
 stopping=[False];signal.signal(signal.SIGTERM,lambda *_:stopping.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stopping.__setitem__(0,True))
 log=(a.output/'metrics.jsonl').open('a',buffering=1);started=time.time()
 def checkpoint():return dict(model=b.state_dict(),ppo=ppo.state_dict(),bank=env.banks.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),recovery_update=iteration,manifest=manifest)
 for iteration in range(start+1,a.updates+1):
  t=time.time();obs,batch,terms,info,error=runner.collect(env,b,ppo,obs,64)
  selected=(batch['obs'][:,-4:].argmax(-1)==1)|(batch['obs'][:,-4:].argmax(-1)==2)
  stats=ppo.update({k:v[selected] for k,v in batch.items()})
  ended=env.completed;env.completed=[]
  counts={k:dict(episodes=sum(int((e['stage']==k).sum()) for e in ended),successes=sum(int((e['success']&(e['stage']==k)).sum()) for e in ended)) for k in (1,2,3)}
  row=dict(update=iteration,seconds=time.time()-started,update_seconds=time.time()-t,ended=counts,stats=stats,raw_reward=float(batch['raw_reward'].mean()));log.write(json.dumps(row)+'\n');print('JOINT_RECOVERY',iteration,json.dumps(counts),'sec',round(row['update_seconds'],1),flush=True)
  if iteration%10==0 or stopping[0] or iteration==a.updates:runner.save(a.output/'latest.pt',checkpoint())
  if iteration%25==0 or iteration==a.updates:
   report,obs=evaluate(env,b,payload,cfg['seed']+100000);(a.output/f'eval-{iteration}.json').write_text(json.dumps(report,indent=2));print('DEVELOPMENT_EVAL',iteration,json.dumps(report),flush=True)
   report,obs=evaluate(env,b,payload,cfg['seed']+200000,chain=True);(a.output/f'chain-{iteration}.json').write_text(json.dumps(report,indent=2));print('CHAIN_EVAL',iteration,json.dumps(report),flush=True)
   runner.save(a.output/f'model-{iteration}.pt',checkpoint())
  if stopping[0] or (a.output/'STOP').exists():runner.save(a.output/'latest.pt',checkpoint());print('GRACEFUL_STOP',iteration,flush=True);break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
