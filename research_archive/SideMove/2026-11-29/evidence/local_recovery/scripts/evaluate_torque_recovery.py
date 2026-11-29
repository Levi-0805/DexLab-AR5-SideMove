"""Original held-out and no-reset chain verification for a research checkpoint."""
import argparse,sys,os,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=128);p.add_argument('--chain-only',action='store_true');p.add_argument('--seed-offset',type=int,default=200000);p.add_argument('--confirmation',type=Path);p.add_argument('--push-bank',type=Path);p.add_argument('--stochastic',action='store_true')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import load_banks
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor_detailed import evaluate
 torch.set_num_threads(4)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=load_banks(a.root/cfg['bank_path'])
 env=JointEnv(a.num_envs,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
 candidate=torch.load(a.policy,map_location='cpu',weights_only=False);b.load_state_dict(candidate['model'])
 if candidate['manifest'].get('insert_phase_clock'):
  from insert_phase_clock import install
  install(env)
 if a.confirmation:
  split=json.loads(a.confirmation.read_text());ix=torch.tensor(split['confirmation_indices']);payload=dict(payload,holdout=payload['holdout'][:,ix],holdout_groups=payload['holdout_groups'][:,ix])
 if a.push_bank:
  assert a.chain_only;extra=torch.load(a.push_bank,map_location='cpu',weights_only=False);assert extra['physically_validated'] and extra['object_write_attempts']==0;states=extra['states'];assert states.shape[1]==172 and len(states)>=a.num_envs;repeat=torch.arange(len(states))%payload['holdout'].shape[1];expanded=payload['holdout'][:,repeat].clone();expanded[0]=states;payload=dict(payload,holdout=expanded,holdout_groups=payload['holdout_groups'][:,repeat])
 for chain in ([True] if a.chain_only else [False,True]):
  started=time.time();result,_=evaluate(env,b,payload,cfg['seed']+a.seed_offset,chain=chain,stochastic=a.stochastic,output=a.output/('chain-diagnostics' if chain else 'skills-diagnostics'))
  result.update(recovery_update=candidate.get('recovery_update'),policy=str(a.policy),push_bank=str(a.push_bank)if a.push_bank else None,stochastic_test_uses='Original environment noise factor, unchanged learned Gaussian std'if a.stochastic else None,seconds=time.time()-started)
  path=a.output/('full-chain.json' if chain else 'skills.json');path.write_text(json.dumps(result,indent=2));print('ORIGINAL_CRITERIA',json.dumps(result),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
