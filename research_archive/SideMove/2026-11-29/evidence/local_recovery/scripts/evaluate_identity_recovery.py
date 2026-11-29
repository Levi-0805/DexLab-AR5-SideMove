"""Original held-out and no-reset chain verification for a research checkpoint."""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=128);p.add_argument('--chain-only',action='store_true');p.add_argument('--seed-offset',type=int,default=200000);p.add_argument('--confirmation',type=Path)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import setup_environment,load_banks
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor import evaluate
 torch.set_num_threads(4)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path'])
 env,payload,_=setup_environment(cfg,payload,a.num_envs,a.device)
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
 candidate=torch.load(a.policy,map_location='cpu',weights_only=False);b.load_state_dict(candidate['model'])
 if a.confirmation:
  split=json.loads(a.confirmation.read_text());ix=torch.tensor(split['confirmation_indices']);payload=dict(payload,holdout=payload['holdout'][:,ix],holdout_groups=payload['holdout_groups'][:,ix])
 for chain in ([True] if a.chain_only else [False,True]):
  started=time.time();result,_=evaluate(env,b,payload,cfg['seed']+a.seed_offset,chain=chain,output=a.output/('chain-diagnostics' if chain else 'skills-diagnostics'))
  result.update(recovery_update=candidate.get('recovery_update'),policy=str(a.policy),seconds=time.time()-started)
  path=a.output/('full-chain.json' if chain else 'skills.json');path.write_text(json.dumps(result,indent=2));print('ORIGINAL_CRITERIA',json.dumps(result),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
