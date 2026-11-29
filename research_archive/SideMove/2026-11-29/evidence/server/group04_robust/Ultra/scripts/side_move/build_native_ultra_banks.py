"""Collect full-size Ultra banks using new-model free contact dynamics."""
import argparse,json,hashlib,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',type=Path,default=ROOT/'configs/SideMoveJointPPOUltraLab.json')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--left-inward',type=float,default=.010)
p.add_argument('--right-inward',type=float,default=.015)
p.add_argument('--proposal-bank',type=Path)
p.add_argument('--proposal-push',type=Path)
p.add_argument('--reuse-dir',type=Path,help='Recheck already measured parts in current native physics before reusing them')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint.runner import load_banks,setup_environment
 from ar5.tasks.side_move.joint.state import reorder_joints,joint_permutation,unpack
 from ar5.tasks.side_move.joint.native_inputs import NativeInputGenerator
 from ar5.tasks.side_move.joint.native_domains import resample_domains
 torch.set_num_threads(4);torch.manual_seed(20261126)
 cfg=json.loads(a.config.read_text());cfg['arm_gain_profile']='warehouse'
 if a.proposal_bank:cfg['bank_path']=str(a.proposal_bank)
 if a.proposal_push:cfg['push_starts_path']=str(a.proposal_push)
 payload,receipt=load_banks(ROOT/cfg['bank_path'])
 push_path=ROOT/cfg['push_starts_path'];push=torch.load(push_path,map_location='cpu',weights_only=False)
 source_hashes=dict(bank=receipt['bank_sha256'],push=hashlib.sha256(push_path.read_bytes()).hexdigest())
 env,payload,source_names=setup_environment(cfg,payload,a.num_envs,a.device)
 if list(push['joint_names'])!=payload['joint_names']:
  push['states']=reorder_joints(push['states'],joint_permutation(push['joint_names'],payload['joint_names']))
 generator=NativeInputGenerator(env,left_inward=a.left_inward,right_inward=a.right_inward)
 a.output.mkdir(parents=True,exist_ok=True);began=time.time();log=[]

 def collect(pool,count,stage,label,family=None):
  cache=a.output/'parts'/(label.replace('/','-')+'.pt');cache.parent.mkdir(exist_ok=True)
  cache_key=hashlib.sha256(json.dumps(dict(source_hashes=source_hashes,stage=stage,family=family,
   left=a.left_inward,right=a.right_inward,model=env.base.lab.fingerprints(),
   generator=hashlib.sha256((ROOT/'ar5/tasks/side_move/joint/native_inputs.py').read_bytes()).hexdigest(),
   physics={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
    ('ar5/lab_control.py','ar5/tasks/side_move/lab_model.py','ar5/tasks/side_move/stage1_probe/env.py','ar5/tasks/side_move/stage1_probe/scene.py')}),sort_keys=True).encode()).hexdigest()
  if cache.exists():
   cached=torch.load(cache,map_location='cpu',weights_only=False)
   if cached['key']==cache_key and len(cached['states'])==count:
    print('REUSE_QUALIFIED',label,count,flush=True);return cached['states'],cached['indices']
  chunks=[];indices=[];accepted=attempted=0
  if a.reuse_dir:
   source=a.reuse_dir/'parts'/cache.name
   if source.exists():
    previous=torch.load(source,map_location='cpu',weights_only=False)
    for i in range(0,len(previous['states']),a.num_envs):
     original=previous['states'][i:i+a.num_envs]
     measured,valid=generator.replay(original,stage,family)
     if valid.any():
      chunks.append(original[valid]);indices.append(previous['indices'][i:i+a.num_envs][valid]);accepted+=int(valid.sum())
    print('REPLAY_QUALIFIED',label,accepted,'of',len(previous['states']),flush=True)
  order=torch.randperm(len(pool));cursor=0;cycles=0
  max_attempts=max(32*a.num_envs,64*count)
  while accepted<count and attempted<max_attempts:
   measured_domain_proposal=family==2 and accepted>0 and attempted>=a.num_envs
   if measured_domain_proposal:
    # Retain the measured receiving contact and draw fresh original-range
    # domains. Both free-dynamics passes remain mandatory; no pose assistance.
    proposal,ix=resample_domains(torch.cat(chunks),torch.cat(indices),a.num_envs)
    states,valid=generator.replay(proposal,stage,family)
   else:
    if cursor>=len(order):order=torch.randperm(len(pool));cursor=0;cycles+=1
    ix=order[cursor:cursor+a.num_envs];cursor+=len(ix)
    states,valid=generator.settle(pool[ix],stage,jitter=cycles>0,family=family)
   _,restored_valid=generator.replay(states,stage,family)
   valid &= restored_valid
   if valid.any():chunks.append(states[valid]);indices.append(ix[valid]);accepted+=int(valid.sum())
   attempted+=len(ix)
   s=generator.last_state
   row=dict(label=label,attempted=attempted,accepted=accepted,requested=count,cycles=cycles,elapsed=time.time()-began,
    proposal_method='measured contact with fresh domain draw' if measured_domain_proposal else 'historical pose',
    median={key:float(s[key][:len(ix)].median()) for key in ('body_force','speed','spin','tilt','clearance','left_gap','platform_load')},
    bottom=s['bottom_load'][:len(ix)].median(0).values.tolist())
   log.append(row);print('NATIVE_BANK',json.dumps(row),flush=True)
   (a.output/'collection.json').write_text(json.dumps(log,indent=2)+'\n')
   if cycles>=2 and accepted==0:raise RuntimeError(f'{label}: no valid starts after two complete source passes')
  if accepted<count:raise RuntimeError(f'{label}: insufficient physical states ({accepted}/{count}); no bank published')
  states,index=torch.cat(chunks)[:count],torch.cat(indices)[:count]
  torch.save(dict(key=cache_key,states=states,indices=index),cache)
  return states,index

 banks={};source_indices={}
 for split,group_key in (('seeds','groups'),('holdout','holdout_groups')):
  banks[split]=[];source_indices[split]=[]
  for stage in range(4):
   stage_rows=[];stage_indices=[]
   for group in payload[group_key][stage].unique().tolist():
    pool_indices=(payload[group_key][stage]==group).nonzero().flatten()
    states,index=collect(payload[split][stage,pool_indices],len(pool_indices),stage,f'{split}/stage{stage+1}/group{group}')
    stage_rows.append(states);stage_indices.append(pool_indices[index])
   banks[split].append(torch.cat(stage_rows));source_indices[split].append(torch.cat(stage_indices))
  banks[split]=torch.stack(banks[split])
 # Group rows above are concatenated in sorted group order, so reconstruct the
 # same quotas rather than keeping the source bank's possibly interleaved mask.
 groups={key:torch.stack([payload[key][k,source_indices[split][k]] for k in range(4)])
         for split,key in [('seeds','groups'),('holdout','holdout_groups')]}
 readies=[];ready_indices=[]
 for rows in banks['seeds']:
  targets=unpack(rows)['target'];median=targets.median(0).values
  selected=int((targets-median).square().sum(-1).argmin());ready_indices.append(selected)
  readies.append(targets[selected].tolist())
 fingerprint={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
  ('ar5/lab_control.py','ar5/tasks/side_move/lab_model.py','ar5/tasks/side_move/stage1_probe/env.py','ar5/tasks/side_move/stage1_probe/scene.py')}
 provenance=dict(kind='Native settled input proposals; no inherited new-model success labels',
  source_hashes=source_hashes,source_indices=source_indices,training_holdout_sources_disjoint=True,
  native_controls=generator.controls,physics_hz=200,object_writes_after_restore=0,
  repeated_sources_use_independent_DR=True,holding_offset_m=[a.left_inward,a.right_inward,.05],
  receiving_curriculum_domain_proposals='measured receiving contacts with fresh original-range domains, double replay required',
  initial_PD_reference='offline static preload, no runtime payload feedforward',
  group_semantics='historical source provenance; not new-policy predecessor endpoints')
 result=dict({key:payload[key] for key in ('recipe','robot_model','urdf_sha256','joint_names')},
  **banks,**groups,stage_ready=readies,holding_ready=readies[3],kinematic_validated=True,
  validated=True,physics_validated=True,qualification_provenance=provenance,arm_gain_profile='warehouse',
  sim_actuation='implicit-pd',physics_hz=200,
  physics_sha256=fingerprint,model_sha256=env.base.lab.fingerprints())
 result['provenance']=provenance
 result['holding_ready_source']=dict(method='New native-state motor-target medoid',seed_index=ready_indices[3])
 result['stage_ready_source_rows']=ready_indices
 joint_path=a.output/'SideMoveJointSideHold-LabNative.pt'
 torch.save(result,joint_path);bank_sha=hashlib.sha256(joint_path.read_bytes()).hexdigest()
 curriculum=[];histories=[];families=[];curriculum_indices=[]
 for family in push['family'].unique().tolist():
  ix=(push['family']==family).nonzero().flatten()
  states,index=collect(push['states'][ix],len(ix),0,f'push/family{family}',family)
  curriculum.append(states);histories.append(push['history'][ix[index]]);families.append(torch.full((len(states),),family))
  curriculum_indices.append(ix[index])
 curriculum_result=dict({key:push[key] for key in ('robot_model','urdf_sha256','source_split')},
  states=torch.cat(curriculum),history=torch.cat(histories),family=torch.cat(families),
  parent_bank_sha256=bank_sha,joint_names=payload['joint_names'],physics_validated=True,
  qualification_provenance=dict(source_hashes=source_hashes,source_indices=torch.cat(curriculum_indices),
   kind='Historical curriculum phases retargeted, free-dynamics remeasured and phase-checked; not freshly completed teacher trajectories',
   object_writes_after_restore=0,physics_sha256=fingerprint,model_sha256=env.base.lab.fingerprints()))
 curriculum_result['legacy_teacher_provenance']={k:push[k] for k in
  ('checkpoint_sha256','policy_iteration','successes','starts','training_start_indices') if k in push}
 for key in ('checkpoint_sha256','policy_iteration','successes','starts','training_start_indices'):
  curriculum_result.pop(key,None)
 torch.save(curriculum_result,a.output/'SideMovePushUltra-LabNative.pt')
 # Publish checksum receipts last: no learner can load a half-built dataset.
 for path,field in ((joint_path,'bank_sha256'),(a.output/'SideMovePushUltra-LabNative.pt','sha256')):
  data=dict(robot_model='dexgym-lab',validated=True,physics_validated=True,
   source_hashes=source_hashes,**{field:hashlib.sha256(path.read_bytes()).hexdigest()})
  path.with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n')
 print('NATIVE_BANKS_COMPLETE',json.dumps(dict(seeds=list(result['seeds'].shape),holdout=list(result['holdout'].shape),
  curriculum=len(curriculum_result['states']),seconds=time.time()-began)),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
