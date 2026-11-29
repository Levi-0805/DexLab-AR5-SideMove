"""No-reset original full-chain test of a searched robot-only motion reference.
This is a physical diagnostic/teacher, explicitly NOT a trained PPO result.
"""
import argparse,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--parameters',type=Path);p.add_argument('--development-seeds',action='store_true');p.add_argument('--carrier',type=Path);p.add_argument('--student',type=Path,required=True);p.add_argument('--beta',type=float,default=.5);p.add_argument('--opener',type=Path,required=True);p.add_argument('--insert',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256);p.add_argument('--seed',type=int,default=20461116)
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
 if a.development_seeds:payload=dict(payload,holdout=payload['seeds'],holdout_groups=payload['groups'])
 original=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);original.load_state_dict(ck['model'])
 from ar5.tasks.side_move.joint.state import capture
 env.reference_alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device);transitions={0:[],1:[],2:[]};transition_seen=torch.zeros(env.num_envs,3,dtype=torch.bool,device=env.device);underlying_advance=env.advance
 def collect_transitions(action):
  old=env.stage.clone();result=underlying_advance(action);_,success,failed,_,_=result
  for k in [0,1,2]:
   ix=(success&~failed&(old==k)&~transition_seen[:,k]).nonzero().flatten()
   if len(ix):
    transition_seen[ix,k]=True;transitions[k].append(dict(source_env_id=ix.cpu(),states=capture(env.base,ix)))
  env.reference_alive&=~(result[2]|result[3]|(result[1]&(old==3)))
  return result
 env.advance=collect_transitions
 teacher=TorqueReference(env,original,torch.load(a.opener,map_location=env.device,weights_only=False)['params'],torch.load(a.insert,map_location=env.device,weights_only=False)['params'],torch.load(a.parameters,map_location=env.device,weights_only=False)['params']if a.parameters else None,torch.load(a.carrier,map_location=env.device,weights_only=False)['params']if a.carrier else None)
 student=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);student.load_state_dict(torch.load(a.student,map_location='cpu',weights_only=False)['model']);assert 0<a.beta<1
 class Mixed:
  def __init__(self):self.records=[]
  @torch.no_grad()
  def act(self,obs,factor,deterministic=False):
   safe_obs=obs.clone();safe_obs[~env.reference_alive]=0;safe_factor=factor.clone();safe_factor[~env.reference_alive]=1;result=list(student.act(safe_obs,safe_factor,deterministic=True));expert=teacher.act(obs,safe_factor,deterministic=True)[0];teacher.records.clear();expert=(expert*env.scale[env.stage]).clamp(env.base.limits[:,0],env.base.limits[:,1])/env.scale[env.stage];selected=env.stage>=1;result[0][selected]=torch.lerp(result[0][selected],expert[selected],a.beta);self.records.append((obs.cpu().clone(),expert.cpu().clone(),selected.cpu().clone()));return tuple(result)
 reference=Mixed();report,_=evaluate(env,reference,payload,a.seed,chain=True,output=a.output/'diagnostics');report.update(solution_type='Mixed expert/learned-policy DAgger collection; NOT pure-policy performance',beta=a.beta,student=str(a.student),parameters=str(a.parameters),opener=str(a.opener),insertion=str(a.insert),profile='torque',carrier=str(a.carrier)if a.carrier else None,development_only=True,development_pool='original training seeds'if a.development_seeds else 'original64holdout now exploratory');(a.output/'result.json').write_text(json.dumps(report,indent=2));print('REFERENCE_FULL_CHAIN',json.dumps(report),flush=True)
 trace=np.load(a.output/'diagnostics/trace.npz');wins=np.any(trace['alive']&trace['success']&~trace['failed']&(trace['stage']==3),axis=0);winning=torch.tensor(wins)
 for k,parts in transitions.items():
  pieces=[];source_ids=[]
  for row in parts:
   mask=winning[row['source_env_id']];pieces.append(row['states'][mask]);source_ids.append(row['source_env_id'][mask])
  states=torch.cat(pieces)if pieces else torch.empty(0,172);envids=torch.cat(source_ids)if source_ids else torch.empty(0,dtype=torch.long)
  torch.save(dict(states=states,source_env_id=envids,physically_validated=True,qualification='Original stage '+str(k)+' success in no-reset complete Hold-winning episodes; no object aid',object_write_attempts=report['object_write_attempts'],stage_to_enter=k+1,original_seed=a.seed,source_report=report),a.output/f'qualified-predecessor-stage{k+1}.pt')
 records=reference.records;observations=torch.stack([r[0] for r in records]);actions=torch.stack([r[1]for r in records]);mask=torch.stack([r[2]for r in records])&winning[None]&torch.from_numpy(trace['alive']);torch.save(dict(expert_labels=True,label_note='Clamped expert targets on physically visited mixed-policy states; labels are NOT the executed blend',obs=observations[mask],action=actions[mask],source_env_id=torch.arange(env.num_envs)[None].expand(mask.shape)[mask],winning_envs=winning,report=report),a.output/'successful-demonstrations.pt');print('DEMONSTRATIONS',int(mask.sum()),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
