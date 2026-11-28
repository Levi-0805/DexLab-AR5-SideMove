"""Build Native fixed-table pregrasp domains with an unreduced rejection ledger."""
import argparse,sys,os,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--count',type=int,default=256);p.add_argument('--split',choices=['train','development','test'],default='train')
p.add_argument('--seed',type=int,default=2026112801);p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--levels',type=int,nargs='+',default=[4,5,6,7,8,9]);p.add_argument('--attempts',type=int,default=5)
p.add_argument('--validate-approach',action='store_true')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.robust.workspace import sample_offsets,spatial_bins,WORKSPACE_LEVELS
 from ar5.tasks.side_move.robust.workspace_pregrasp import solve_workspace_pregrasp as solve_pregrasp
 from ar5.tasks.side_move.robust.pregrasp import original_start_gate
 from ar5.tasks.side_move.robust.approach import approach
 qualification_hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()for path in [ROOT/'ar5/tasks/side_move/robust'/name for name in ['domain.py','pregrasp.py','approach.py','workspace.py','workspace_pregrasp.py']]}
 torch.set_num_threads(4);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 parent=torch.load(a.parent,map_location='cpu',weights_only=False)
 cfg=dict(parent['manifest']['config']);cfg.update(lab_root='.migration-cache/dexgym-lab',num_envs=a.num_envs)
 payload,receipt=runner.load_banks(ROOT/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 b=env.base;assert b.lab.implicit and env.observation_dim==165 and b.physics_dt==.005
 if a.split=='train':pool=payload['seeds'][0];source_pool=torch.arange(len(pool))
 elif a.split=='development':pool=payload['holdout'][0,:256];source_pool=torch.arange(256)
 else:pool=payload['holdout'][0,256:];source_pool=torch.arange(256,512)
 gen=torch.Generator().manual_seed(a.seed)
 source_index=torch.randperm(len(pool),generator=gen)[:a.count] if a.count<=len(pool) else torch.randint(len(pool),(a.count,),generator=gen)
 table=payload['seeds'][0,:,131:134].median(0).values;center=payload['seeds'][0,:,118:121].median(0).values
 states=[];proposals=[];metadata=[];began=time.time();all_ids=torch.arange(a.num_envs,device=a.device)
 for level in a.levels:
  offsets=sample_offsets(a.count,level,gen,include_corners=a.split=='train');level_accepted=0
  for start in range(0,a.count,a.num_envs):
   ix=source_index[start:start+a.num_envs];off=offsets[start:start+a.num_envs];n=len(ix)
   proposed,ik,details=solve_pregrasp(b,pool[ix],off,table,center,a.attempts)
   # Fixed scene batch size; padding never contributes to denominators or banks.
   repeat=torch.arange(a.num_envs)%n;stage=torch.zeros(a.num_envs,dtype=torch.long,device=a.device)
   if a.validate_approach:
    approach_valid=approach(env,proposed[repeat],payload['seeds'][0,0])[:n]
   else:
    approach_valid=torch.ones(n,dtype=torch.bool)
    env.restore(proposed[repeat],all_ids,stage)
   original,attempted=guards(env);physical=torch.ones(a.num_envs,dtype=torch.bool,device=a.device)
   try:
    for tick in range(15):
     b.physics()
     if tick>=12:physical &= original_start_gate(env.state())
   finally:unguard(env,original)
   assert not attempted,'Object writes during qualification'
   measured=capture(b,all_ids[:n]);valid=ik&approach_valid&physical[:n].cpu()&torch.isfinite(measured).all(-1)
   quat=measured[:,121:125];w,x,y,z=quat.unbind(-1)
   actual_yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
   yaw_error=torch.atan2(torch.sin(actual_yaw-torch.deg2rad(off[:,2])),torch.cos(actual_yaw-torch.deg2rad(off[:,2])))
   pose_valid=((measured[:,118:121]-proposed[:,118:121]).norm(dim=-1)<.005)&(yaw_error.abs()<torch.deg2rad(torch.tensor(2.)))
   valid &= pose_valid
   # Accepted motor/load states must remain valid after the actual training reset.
   env.restore(measured[repeat],all_ids,stage);original,attempted=guards(env)
   replay=torch.ones(a.num_envs,dtype=torch.bool,device=a.device)
   try:
    for tick in range(15):
     b.physics()
     if tick>=12:replay &= original_start_gate(env.state())
   finally:unguard(env,original)
   assert not attempted
   valid &= replay[:n].cpu();level_accepted+=int(valid.sum())
   bins=spatial_bins(off)
   for j in range(n):
    metadata.append(dict(level=level,bin=int(bins[j]),offset=off[j].tolist(),source_index=int(source_pool[ix[j]]),
       ik_valid=bool(ik[j]),approach_valid=bool(approach_valid[j]),physical_valid=bool(physical[j]),replay_valid=bool(replay[j]),accepted=bool(valid[j]),
       measured_box_xyz=measured[j,118:121].tolist(),measured_box_quaternion=quat[j].tolist(),measured_yaw_degrees=float(torch.rad2deg(actual_yaw[j])),pose_fidelity_valid=bool(pose_valid[j]),
       left_margin=float(details[0]['margin'][j]),right_margin=float(details[1]['margin'][j]),
       record_index=len(states) if valid[j] else None))
    if valid[j]:states.append(measured[j]);proposals.append(proposed[j])
   print('V4_QUALIFY',a.split,level,start+n,'/',a.count,'accepted',level_accepted,flush=True)
  print('V4_LEVEL_COMPLETE',level,level_accepted,a.count,flush=True)
 report=dict(version=4,parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),parent_iteration=parent.get('iteration'),
   robot_model='dexgym-lab',simulation='implicit-pd',physics_hz=200,policy_hz=50,observation_dim=165,actions=26,
   split=a.split,seed=a.seed,fixed_table_xy=table[:2].tolist(),nominal_table=table.tolist(),nominal_box=center.tolist(),
   workspace_levels={str(k):WORKSPACE_LEVELS[k] for k in a.levels},bins_by_level={str(k):16 for k in a.levels},
   approach_kind='native-home-v4',z_semantics='Box rests on a horizontal support whose height varies; table XY is fixed',
   split_limitation='Disjoint bank source indices; historical generated states are not independent real trajectories',
   forced_boundary_corners=a.split=='train',
   object_writes_after_restore=0,approach_from_home_validated=a.validate_approach,
   stage0_static_and_replay_validated=True,full_chain_policy_validated=False,
   physics_sha256=payload.get('physics_sha256'),qualification_sha256=qualification_hashes,model_sha256=b.lab.fingerprints(),
   source_bank_sha256=receipt['bank_sha256'],joint_names=payload['joint_names'],ledger=metadata,
   counts={str(k):dict(proposed=sum(m['level']==k for m in metadata),ik=sum(m['level']==k and m['ik_valid']for m in metadata),accepted=sum(m['level']==k and m['accepted']for m in metadata)) for k in a.levels},
   seconds=time.time()-began)
 a.output.mkdir(parents=True,exist_ok=True);runner.save(a.output/'starts.pt',dict(states=torch.stack(states) if states else torch.empty(0,144),proposals=torch.stack(proposals)if proposals else torch.empty(0,144),canonical=payload['seeds'][0,0].clone(),metadata=[m for m in metadata if m['accepted']],report=report))
 # Non-finite rejected IK residuals are missing values, never JSON Infinity.
 import math
 for m in metadata:
  for key in ['left_margin','right_margin']:
   if not math.isfinite(m[key]):m[key]=None
 runner.atomic_json(a.output/'coverage.json',report)
 print('V4_NATIVE_BANK_COMPLETE',json.dumps(report['counts']),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
