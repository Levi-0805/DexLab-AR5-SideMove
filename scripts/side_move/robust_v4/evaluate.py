"""Evaluate Native V4 continuous home-to-hold chains without training resets."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(Path(__file__).parent)]
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--domains',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=256)
p.add_argument('--levels',type=int,nargs='+',default=[1,2,3])
p.add_argument('--final-test',action='store_true')
p.add_argument('--stochastic',action='store_true')
p.add_argument('--seed',type=int,default=2026112891)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import hashlib,torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from ar5.tasks.side_move.robust.evaluation import evaluate_domain
 from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol
 from align_lift_side_reward import install
 torch.set_num_threads(4);install()
 saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 cfg=dict(saved['manifest']['config']);cfg['lab_root']='.migration-cache/dexgym-lab'
 payload,receipt=runner.load_banks(ROOT/cfg['bank_path'])
 env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 model=IndependentBundle(165,env.ready,env.scale,env.initial_std,a.seed).to(a.device)
 model.load_state_dict(saved['model'])
 replay_path=ROOT/'artifacts/robust_v4/parent-replay.pt'
 replay=torch.load(replay_path,map_location='cpu',weights_only=False)
 assert replay['joint_names']==payload['joint_names']
 if saved['manifest'].get('version')==4:
  assert hashlib.sha256(replay_path.read_bytes()).hexdigest()==saved['manifest']['parent_replay_sha256']
 install_parent_protocol(env,replay)
 if saved['manifest'].get('gentle_motion'):
  from ar5.tasks.side_move.robust.gentle import install as install_gentle
  install_gentle(env,saved['manifest']['gentle_motion'])
 if 'ppo'in saved:
  for policy,ceiling in zip(model.policies,saved['ppo']['noise_ceiling']):policy.noise_ceiling_factor=ceiling
 elif a.stochastic:
  raise ValueError('Training-noise evaluation requires the saved PPO noise ceilings')
 data=torch.load(a.domains/'starts.pt',map_location='cpu',weights_only=False)
 assert data['report']['split']==('test'if a.final_test else 'development')
 assert data['report']['model_sha256']==env.base.lab.fingerprints()
 assert data['report']['source_bank_sha256']==receipt['bank_sha256']
 assert data['report']['joint_names']==payload['joint_names']
 a.output.mkdir(parents=True,exist_ok=True)
 reports={}
 for level in a.levels:
  mask=torch.tensor([m['level']==level for m in data['metadata']],dtype=torch.bool)
  if not mask.any():
   reports[str(level)]=dict(success_rate=0.,note='No qualified initialization; domain remains unsolved')
  else:
   domain=dict(states=data['states'][mask],proposals=data['proposals'][mask],canonical=data['canonical'],metadata=[m for m in data['metadata']if m['level']==level],report=data['report'])
   reports[str(level)]=evaluate_domain(env,model,payload,domain,a.seed+level,stochastic=a.stochastic,final_test=a.final_test,from_home=True)
  runner.atomic_json(a.output/f'level-{level}.json',reports[str(level)])
  print('V4_CHAIN',level,reports[str(level)],flush=True)
 old=evaluate_domain(env,model,payload,None,a.seed+100,stochastic=a.stochastic,final_test=a.final_test)
 runner.atomic_json(a.output/'summary.json',dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),domains_sha256=hashlib.sha256((a.domains/'starts.pt').read_bytes()).hexdigest(),split=data['report']['split'],levels=reports,old_domain=old))
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
