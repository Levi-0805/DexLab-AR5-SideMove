"""Distill robot-only successful references into the unchanged private MLPs.
This is explicitly supervised initialization before PPO, not a PPO result.
"""
from pathlib import Path
import argparse,sys,json,time,hashlib
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=4000);p.add_argument('--seed',type=int,default=271127);p.add_argument('--profile',choices=['Ultra','torque'],default='Ultra');a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True)
import torch
from ar5.tasks.side_move.joint.ppo import IndependentBundle
from motor_identity_init import initialize,protect
from torch import nn
torch.set_num_threads(4);torch.manual_seed(a.seed);device='cuda:0';parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);d=torch.load(a.data,map_location='cpu',weights_only=False);obs=d['obs'].to(device);action=d['action'].to(device);stage=obs[:,-4:].argmax(-1);env_id=d['source_env_id'].to(device);assert len(obs)>100
m=parent['manifest'];ready=torch.tensor(m['ready'],device=device);scale=torch.tensor(m['action_scale'],device=device)
# Initial standard deviations are copied exactly for retained policies, replaced below for new ones.
# Reconstruct each command from the NEXT recorded motor target, which is the
# actual environment-clamped target. Drop each trajectory's final frame.
raw_action=action.clone();keep=torch.ones(len(obs),dtype=torch.bool,device=device)
if not d.get('expert_labels',False):
 for family in env_id.unique():
  ix=(env_id==family).nonzero().flatten();action[ix[:-1]]=obs[ix[1:],52:78]*torch.pi/scale[stage[ix[:-1]]];keep[ix[-1]]=False
label_correction=float(((action-raw_action)*scale[stage]).abs().max());obs=obs[keep];action=action[keep];env_id=env_id[keep];stage=stage[keep]
std=torch.stack([parent['model'][f'policies.{k}.initial_std']for k in range(4)]).to(device);b=IndependentBundle(obs.shape[-1],ready,scale,std,a.seed).to(device)
for k in range(2 if a.profile=='Ultra'else 1):
 prefix=f'policies.{k}.';b.policies[k].load_state_dict({key[len(prefix):]:v for key,v in parent['model'].items() if key.startswith(prefix)})
new_stages=[2,3]if a.profile=='Ultra'else[1,2,3];retained=list(range(min(new_stages)));rows=[];metadata=[];began=time.time();handles=[]
for k in new_stages:
 policy=b.policies[k];selected=(stage==k).nonzero().flatten();assert len(selected)>50
 generator=torch.Generator(device=device).manual_seed(a.seed+k);families=env_id[selected].unique();assert len(families)>=5
 shuffled=families[torch.randperm(len(families),generator=generator,device=device)];held=shuffled[:max(1,len(families)//10)];isval=torch.isin(env_id[selected],held);train=selected[~isval];val=selected[isval]
 # Fit normalization on the training trajectories only.
 policy.norm.update(obs[train,:-4]);metadata.append(initialize(policy,scale[k]));handles+=protect(policy)
 physical_std=torch.full((26,),.001 if k<3 else .0003,device=device)
 for sl in [slice(7,13),slice(20,26)]:physical_std[sl]=.003 if k<3 else .001
 with torch.no_grad():policy.initial_std.copy_(physical_std/scale[k]);policy.log_std.copy_((physical_std/scale[k]).log())
 # Split by complete source environment to avoid falsely independent frames.
 # Data collection itself is on development starts; later closed-loop tests determine usability.

 optimizer=torch.optim.Adam(policy.actor.parameters(),lr=3e-4,eps=1e-8);best=float('inf');beststate=None
 for step in range(a.steps):
  ix=train[torch.randint(len(train),(min(2048,len(train)),),generator=generator,device=device)];prediction=policy.actor(policy.norm(obs[ix]));error=(prediction-action[ix])*scale[k]
  tolerances=torch.full((26,),.002,device=device)
  for sl in [slice(7,13),slice(20,26)]:tolerances[sl]=.005
  loss=(error/tolerances).square().mean();optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(policy.actor.parameters(),10.);optimizer.step()
  if step%200==0 or step==a.steps-1:
   with torch.no_grad():
    errors=(policy.actor(policy.norm(obs[val]))-action[val])*scale[k];rmse=float(errors.square().mean().sqrt());maximum=float(errors.abs().max());metric=dict(stage=k,step=step,validation_frame_rmse_rad=rmse,validation_max_rad=maximum,loss=float(loss),seconds=time.time()-began);rows.append(metric);print('BC',json.dumps(metric),flush=True)
    if rmse<best:best=rmse;beststate={key:v.detach().clone()for key,v in policy.state_dict().items()}
 policy.load_state_dict(beststate)
manifest=dict(insert_phase_clock=bool(d.get('insert_phase_clock',False)),parent_iteration=parent['iteration'],profile=a.profile,config=m['config'],kind='Robot-only reference supervised initialization before PPO',inference_architecture_unchanged=True,observation_dim=obs.shape[-1],actions=26,physical_gates_unchanged=True,physics_unchanged=True,retained_stages=retained,new_stages=new_stages,motor_identity=metadata,demonstration_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),demonstration_source=str(a.data),labels=('Clamped expert targets on mixed-rollout observations; not executed-blend labels'if d.get('expert_labels',False)else 'Next captured motor targets, exactly including simulator joint-limit clamping; final frame of each winning environment dropped'),max_label_correction_rad=label_correction,source_report=d['report'],split_note='Supervised validation holds out entire demonstration environments; closed-loop evaluation is still required')
torch.save(dict(model=b.state_dict(),manifest=manifest,parent_iteration=parent['iteration']),a.output/'initialized.pt');(a.output/'metrics.json').write_text(json.dumps(rows,indent=2));(a.output/'protocol.json').write_text(json.dumps(manifest,indent=2));print('BC_SAVED',str(a.output/'initialized.pt'),flush=True)
