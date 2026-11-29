"""Frozen-policy physical diagnostics; original success criteria, no object aid."""
import argparse, json, os, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--steps',type=int,default=400)
p.add_argument('--num-envs',type=int,default=64)
p.add_argument('--profile',choices=['Ultra','torque'],default='Ultra')
p.add_argument('--probe-inward',action='store_true',help='Controlled IK reachability experiment, not policy success')
p.add_argument('--probe-grid',action='store_true',help='Eight matched groups: original, freeze, then 5-30 mm inward')
p.add_argument('--probe-bilateral',action='store_true',help='Matched 4x4 inward offsets, both arms, frozen targets')
p.add_argument('--probe-feedback',action='store_true',help='Keep original feedback policy while applying the matched joint offsets')
p.add_argument('--actor-from-stage',type=int,choices=[0,1,2,3],default=2)
p.add_argument('--policy',type=Path,help='Recovery model to evaluate with frozen original environment and criteria')
p.add_argument('--chain-to-lift',action='store_true')
p.add_argument('--clock-ablation',action='store_true',help='Matched groups: original, actor dwell masked, actor age masked, both')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();sys.path.insert(0,str(a.root));a.output.mkdir(parents=True,exist_ok=True)
if a.profile=='torque':os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
app=AppLauncher(a)
try:
 import torch, numpy as np
 from ar5.tasks.side_move.joint import runner
 load_banks=runner.load_banks
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from ar5.tasks.side_move.joint.bootstrap import guards,unguard
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.lift_probe.logic import motion_gate
 from ar5.tasks.side_move.stage3_probe_v1_side.logic import success_gate
 torch.set_num_threads(4)
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False)
 cfg=ck['manifest']['config'];torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
 payload,_=load_banks(a.root/cfg['bank_path'])
 if a.profile=='Ultra':env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 else:
  from ar5.tasks.side_move.joint.env import JointEnv
  from ar5.tasks.side_move.joint.bank import ResetBank
  env=JointEnv(a.num_envs,a.device,cfg['seed'],holding_ready=payload.get('holding_ready'),stage_ready=payload['stage_ready'])
  env.banks=ResetBank(payload['seeds'],payload['groups'],seed=cfg['seed'])
 bundle=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device)
 model_ck=torch.load(a.policy,map_location='cpu',weights_only=False) if a.policy else ck
 bundle.load_state_dict(model_ck['model']);bundle.eval()
 if a.actor_from_stage!=2:
  source=bundle.policies[a.actor_from_stage]
  bundle.policies[2].load_state_dict(source.state_dict())
  with torch.no_grad():
   for net in (bundle.policies[2].actor,bundle.policies[2].critic):
    net[0].bias.add_(net[0].weight[:,-4+a.actor_from_stage]-net[0].weight[:,-2])
   ratio=env.scale[a.actor_from_stage]/env.scale[2]
   policy=bundle.policies[2]
   policy.actor[-1].weight.mul_(ratio[:,None]);policy.actor[-1].bias.mul_(ratio)
   policy.log_std.add_(ratio.log());policy.initial_std.mul_(ratio)
 ids=torch.arange(a.num_envs,device=env.device)
 gen=torch.Generator().manual_seed(cfg['seed']+100000)
 groups=4 if a.clock_ablation else 16 if a.probe_bilateral else 8
 if a.probe_grid or a.probe_bilateral or a.clock_ablation:
  assert a.num_envs%groups==0
  ix=torch.randperm(payload['holdout'].shape[1],generator=gen)[:a.num_envs//groups].repeat(groups)
 else:ix=torch.randperm(payload['holdout'].shape[1],generator=gen)[:a.num_envs]
 initial_stage=0 if a.chain_to_lift else 2
 env.restore(payload['holdout'][initial_stage,ix],ids,torch.full_like(ids,initial_stage))
 original,attempted=guards(env)
 records={};alive=torch.ones_like(ids,dtype=torch.bool);wins=torch.zeros_like(alive)
 keys=['clearance','platform_load','weight','bottom_load','palm_load','thumb_side_load','side_support_load','finger_count','tilt','xy_drift','height_error','yaw_error','speed','spin','body_force','arm_table_force','hand_table_force','palm_gap','reach','pos','palms','R','table_pos','natural_open_history','left_gap','right_down','roll','com_edge','left_up_force','support_x','x_error','yaw']
 chain_completions=[0,0,0,0]
 start=time.time()
 with torch.no_grad():
  for step in range(a.steps):
   s=env.state();obs=env.observation(s)
   if a.clock_ablation:
    clock_group=ids//(a.num_envs//4)
    obs[(clock_group==1)|(clock_group==3),138]=0.
    obs[(clock_group==2)|(clock_group==3),137]=0.
   action=bundle.act(obs,env.noise_factor(s),deterministic=True)[0]
   if (a.probe_inward or a.probe_grid or a.probe_bilateral) and step>=100:
    if step==100:
     anchor=action.clone();q=anchor[:,:7]*env.scale[2,:7]
     T,_=env.base.arms[0].fk_jac(q)
     if a.probe_bilateral:
      group=ids//(a.num_envs//groups);offsets=(group//4)*.010
     elif a.probe_grid:
      group=ids//(a.num_envs//8)
      offsets=(group-1).clamp_min(0)*.005
     else:offsets=torch.linspace(0,.040,8,device=env.device)[ids%8]
     desired=T[:,:3,3]-offsets[:,None]*s['R'][:,:,1]
     solved,_=env.base.arms[0].solve(q,desired,T[:,:3,:3],iterations=60)
     delta=(solved-q)/env.scale[2,:7]
     if a.probe_bilateral:
      qr=anchor[:,13:20]*env.scale[2,13:20];Tr,_=env.base.arms[1].fk_jac(qr)
      target=Tr[:,:3,3]+(group%4)[:,None]*.005*s['R'][:,:,1]
      solvedr,_=env.base.arms[1].solve(qr,target,Tr[:,:3,:3],iterations=60)
      deltar=(solvedr-qr)/env.scale[2,13:20]
    corrected=action.clone() if a.probe_feedback else anchor.clone()
    corrected[:,:7]+=delta*min(1.,(step-100)/60.)
    if a.probe_bilateral:corrected[:,13:20]+=deltar*min(1.,(step-100)/60.)
    action=torch.where((group>0)[:,None],corrected,action) if a.probe_grid else corrected
   action[~alive]=env.base.targets[~alive]/env.scale[env.stage[~alive]]
   old_stage=env.stage.clone()
   _,success,failed,timeout,info=env.advance(action);s=info['state']
   data={k:s[k] for k in keys};data.update(alive=alive,stage=old_stage,dwell=env.base.dwell,success=success,failed=failed,timeout=timeout,gate=success_gate(s),motion_gate=motion_gate(s,3),action=action,joints=env.base.robot.data.joint_pos[:,env.base.ids],raw_filter_forces=env.base.scene['box_contact'].data.force_matrix_w[:,0],joint_tracking_error=env.base.targets-env.base.robot.data.joint_pos[:,env.base.ids])
   for k,v in data.items():records.setdefault(k,[]).append(v.detach().cpu().numpy().copy())
   newly=alive&success&~failed&(old_stage==2)
   if step in (0,100,200) or (newly.any() and not (a.output/'first-success-physics.pt').exists()):
    selected=newly.nonzero().flatten()[:1] if newly.any() else ids[:1]
    name='first-success-physics.pt' if newly.any() else f'physics-step-{step}.pt'
    torch.save(dict(states=capture(env.base,selected).cpu(),step=step,holdout_indices=ix[selected.cpu()].tolist(),success=bool(newly.any()),joint_names=payload['joint_names'],stage=int(old_stage[selected[0]])),a.output/name)
   wins|=newly
   if a.chain_to_lift:
    for k in range(3):chain_completions[k]+=int((alive&success&~failed&(old_stage==k)).sum())
    for k in range(2):
     selected=(alive&success&~failed&(old_stage==k)).nonzero().flatten()
     if len(selected):
      before=capture(env.base,selected)
      env.enter(selected,torch.full_like(selected,k+1))
      assert torch.equal(before,capture(env.base,selected))
    alive &= ~(newly|failed|timeout)
   else:alive &= ~(success|failed|timeout)
   if step%50==0:print('DIAG',step,'alive',int(alive.sum()),'wins',int(wins.sum()),'seconds',round(time.time()-start,1),flush=True)
   if not alive.any():break
 np.savez_compressed(a.output/'trace.npz',**{k:np.stack(v) for k,v in records.items()})
 result=dict(iteration=ck['iteration'],recovery_update=model_ck.get('recovery_update'),policy=str(a.policy) if a.policy else 'frozen original',num_envs=a.num_envs,steps=step+1,successes=int(wins.sum()),object_write_attempts=len(attempted),seconds=time.time()-start,holdout_indices=ix.tolist(),probe_inward=a.probe_inward,probe_grid=a.probe_grid,probe_feedback=a.probe_feedback,actor_from_stage=a.actor_from_stage)
 if a.probe_grid:result['matched_groups']=[dict(group=i,intervention='original' if i==0 else 'frozen action' if i==1 else f'frozen action + {(i-1)*5}mm inward',successes=int(wins[i*(a.num_envs//8):(i+1)*(a.num_envs//8)].sum()),candidates=a.num_envs//8) for i in range(8)]
 if a.probe_bilateral:result['matched_groups']=[dict(group=i,left_inward_mm=(i//4)*10,right_inward_mm=(i%4)*5,successes=int(wins[i*(a.num_envs//groups):(i+1)*(a.num_envs//groups)].sum()),candidates=a.num_envs//groups) for i in range(groups)]
 if a.chain_to_lift:result['chain_completions']=chain_completions
 if a.clock_ablation:result['matched_groups']=[dict(group=i,intervention=['original','actor dwell input masked','actor age input masked','both actor clocks masked'][i],successes=int(wins[i*(a.num_envs//4):(i+1)*(a.num_envs//4)].sum()),candidates=a.num_envs//4) for i in range(4)]
 (a.output/'result.json').write_text(json.dumps(result,indent=2));print('RESULT',result,flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
