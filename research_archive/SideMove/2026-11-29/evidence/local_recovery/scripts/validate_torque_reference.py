"""No-reset original full-chain test of a searched robot-only motion reference.
This is a physical diagnostic/teacher, explicitly NOT a trained PPO result.
"""
import argparse,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--parameters',type=Path);p.add_argument('--opener',type=Path,required=True);p.add_argument('--insert',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256);p.add_argument('--seed',type=int,default=20461116)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';app=AppLauncher(a)
try:
 import torch,numpy as np
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor_detailed import evaluate
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from torque_reference_controller import TorqueReference
 torch.set_num_threads(4);ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);env=JointEnv(a.num_envs,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 original=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);original.load_state_dict(ck['model'])
 reference=TorqueReference(env,original,torch.load(a.opener,map_location=env.device,weights_only=False)['params'],torch.load(a.insert,map_location=env.device,weights_only=False)['params'],torch.load(a.parameters,map_location=env.device,weights_only=False)['params']if a.parameters else None);report,_=evaluate(env,reference,payload,a.seed,chain=True,output=a.output/'diagnostics');report.update(solution_type='Searched robot-only motion reference; not a trained PPO policy',parameters=str(a.parameters));(a.output/'result.json').write_text(json.dumps(report,indent=2));print('REFERENCE_FULL_CHAIN',json.dumps(report),flush=True)
 trace=np.load(a.output/'diagnostics/trace.npz');wins=np.any(trace['alive']&trace['success']&~trace['failed']&(trace['stage']==3),axis=0);winning=torch.tensor(wins)
 records=reference.records;observations=torch.stack([r[0] for r in records]);actions=torch.stack([r[1]for r in records]);mask=torch.stack([r[2]for r in records])&winning[None]&torch.from_numpy(trace['alive']);torch.save(dict(obs=observations[mask],action=actions[mask],source_env_id=torch.arange(env.num_envs)[None].expand(mask.shape)[mask],winning_envs=winning,report=report),a.output/'successful-demonstrations.pt');print('DEMONSTRATIONS',int(mask.sum()),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
