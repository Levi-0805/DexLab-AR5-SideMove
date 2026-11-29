"""PPO fork retaining Push/Insert, with continuous negative-branch Lift/Hold.

Development bank is explicitly unqualified; this script cannot deploy anything.
"""
import argparse,sys,os,json,time,signal,hashlib,types
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=512);p.add_argument('--updates',type=int,default=300);p.add_argument('--seed',type=int,default=20261127);p.add_argument('--resume',type=Path);p.add_argument('--evaluate-only',action='store_true')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from ar5.tasks.side_move.joint.evaluation import evaluate
 from recovery_interventions import apply
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=json.loads(a.config.read_text());cfg.update(minibatch=2048,epochs=3,actor_lr=1e-5,actor_lr_by_stage=[1e-5]*4,min_actor_lr_by_stage=[2e-6]*4)
 payload,receipt=runner.load_banks(Path(cfg['bank_path']));env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 assert env.base.robot.joint_names==parent['manifest']['robot_joint_names']
 assert ((env.ready>=env.base.limits[:,0])&(env.ready<=env.base.limits[:,1])).all()
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,a.seed).to(env.device)
 # Earlier successful skills keep exactly their original weights and normalizers.
 for k in (0,1):
  prefix=f'policies.{k}.';b.policies[k].load_state_dict({key[len(prefix):]:v for key,v in parent['model'].items() if key.startswith(prefix)})
 ppo=IndependentPPO(b,cfg);start=0
 if a.resume:
  old=torch.load(a.resume,map_location=env.device,weights_only=False);b.load_state_dict(old['model']);ppo.load_state_dict(old['ppo']);start=old['recovery_update']
  if 'bank' in old:env.banks.load_state_dict(old['bank'])
 apply(env,repair_lift=True,contact_noise=.3,dwell_potential=2.)
 env.banks.stage_probs=types.MethodType(lambda self:torch.tensor([.05,.05,.55,.35]),env.banks)
 obs=env.reset(a.seed)
 if not a.resume:
  for k in (2,3):b.policies[k].norm.update(obs[obs[:,-4:].argmax(-1)==k,:-4])
 if a.resume and 'rng'in old:
  torch.set_rng_state(old['rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in old['cuda_rng']])
 manifest=dict(parent_iteration=parent['iteration'],parent_checkpoint_sha256=hashlib.sha256((a.root/'frozen/latest.pt').read_bytes()).hexdigest(),config=cfg,seed=a.seed,bank_sha256=receipt['bank_sha256'],fresh_stages=[2,3],retained_stages=[0,1],stages_in_code_zero_based=True,ready=env.ready.tolist(),action_scale=env.scale.tolist(),initial_std=env.initial_std.tolist(),success_gates_unchanged=True,physics_unchanged=True,qualification='development; production qualification pending',bank_provenance=payload['recovery_provenance'])
 for name in ['train_negative_recovery.py','recovery_interventions.py']:
  path=Path(__file__).with_name(name);manifest.setdefault('research_source_sha256',{})[name]=hashlib.sha256(path.read_bytes()).hexdigest();(a.output/name).write_text(path.read_text())
 (a.output/'protocol.json').write_text(json.dumps(manifest,indent=2))
 if a.evaluate_only:
  report,_=evaluate(env,b,payload,cfg['seed']+200000,chain=True);(a.output/'initial-full-chain.json').write_text(json.dumps(report,indent=2));print('INITIAL_CHAIN',json.dumps(report),flush=True);sys.stdout.flush();os._exit(0)
 stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
 began=time.time();log=(a.output/'metrics.jsonl').open('a',buffering=1)
 def checkpoint():return dict(model=b.state_dict(),ppo=ppo.state_dict(),bank=env.banks.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),recovery_update=iteration,manifest=manifest)
 iteration=start;runner.save(a.output/'initial.pt',checkpoint())
 for iteration in range(start+1,a.updates+1):
  t=time.time();obs,batch,terms,info,error=runner.collect(env,b,ppo,obs,64)
  selected=batch['obs'][:,-4:].argmax(-1)>=2
  stats=ppo.update({k:v[selected] for k,v in batch.items()})
  ended=env.completed;env.completed=[];counts={k:dict(episodes=sum(int((e['stage']==k).sum()) for e in ended),successes=sum(int((e['success']&(e['stage']==k)).sum()) for e in ended)) for k in range(4)}
  row=dict(update=iteration,seconds=time.time()-began,update_seconds=time.time()-t,ended=counts,stats=stats);log.write(json.dumps(row)+'\n');print('NEGATIVE_PPO',iteration,json.dumps(counts),'sec',round(row['update_seconds'],1),flush=True)
  if iteration%10==0 or stop[0] or iteration==a.updates:runner.save(a.output/'latest.pt',checkpoint())
  if iteration%25==0 or iteration==a.updates:
   report,obs=evaluate(env,b,payload,cfg['seed']+200000,chain=True);(a.output/f'chain-{iteration}.json').write_text(json.dumps(report,indent=2));print('FULL_CHAIN',iteration,json.dumps(report),flush=True)
   report,obs=evaluate(env,b,payload,cfg['seed']+100000);(a.output/f'development-skills-{iteration}.json').write_text(json.dumps(report,indent=2));print('DEVELOPMENT_SKILLS',iteration,json.dumps(report),flush=True)
   runner.save(a.output/f'model-{iteration}.pt',checkpoint())
  if stop[0] or (a.output/'STOP').exists():runner.save(a.output/'latest.pt',checkpoint());print('GRACEFUL_STOP',iteration,flush=True);break
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
