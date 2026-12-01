"""Interface/physics smoke only; does not waive the production whole-hand gate."""
import argparse,sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/side_move/robust_v4')]
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.wholehand_merge import WholeHandController
 from motor_identity_init import protect
 torch.set_num_threads(4);torch.manual_seed(2026120110)
 parent=torch.load(ROOT/'artifacts/wholehand_20261201/gpu6-u5800.pt',weights_only=False,map_location='cpu')
 cfg=dict(parent['manifest']['config'],lab_root='.migration-cache/dexgym-lab',epochs=1,minibatch=512,
          actor_lr_by_stage=[5e-6,8e-6,8e-6,5e-6],min_actor_lr_by_stage=[1e-7]*4)
 payload,_=runner.load_banks(ROOT/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,32,a.device)
 bundle=IndependentBundle(165,env.ready,env.scale,env.initial_std).to(a.device);bundle.load_state_dict(parent['model'])
 handles=[h for k in (2,3) for h in protect(bundle.policies[k])]
 seeds=torch.load(ROOT/'artifacts/wholehand_20261201/seeds.pt',weights_only=False,map_location='cpu')
 center=seeds['states'][:,92:118].median(0).values.tolist()
 # Match the production hand-head/variance initialization without claiming
 # these seed labels are a qualified teacher or bypassing the teacher gate.
 for k in (2,3):
  policy=bundle.policies[k];cols=env.base.hand_columns
  with torch.no_grad():
   policy.actor[-1].weight[cols]=0.
   policy.actor[-1].bias[cols]=torch.tensor(center,device=a.device)[cols]/env.scale[k,cols]
   policy.initial_std[cols]=.006/env.scale[k,cols]
   policy.log_std[cols]=policy.initial_std[cols].log()
 control=WholeHandController(env,{str(k):dict(target_rad=center) for k in (2,3)})
 ids=torch.arange(32,device=a.device);stages=torch.arange(4,device=a.device).repeat_interleave(8)
 env.restore(payload['seeds'][:,:8].reshape(32,144),ids,stages)
 before=capture(env.base,ids);servo=env.base.servo.capture(ids).clone();env.enter(ids,(stages+1)%4)
 assert torch.equal(before,capture(env.base,ids)) and torch.equal(servo,env.base.servo.capture(ids))
 env.enter(ids,stages);obs=env.observation();ppo=IndependentPPO(bundle,cfg)
 obs,batch,terms,info,error=runner.collect(env,bundle,ppo,obs,8);stats=ppo.update(batch)
 assert set(stats)=={0,1,2,3} and torch.isfinite(obs).all() and control.attempted_writes==0
 assert all(v['actor_steps']>0 and v['critic_steps']>0 for v in stats.values()),stats
 saved=control.state_dict();control.enter(ids,stages);control.load_state_dict(saved)
 assert torch.equal(control.streak,saved['streak']) and torch.equal(control.previous_delta,saved['previous_delta'])
 a.output.parent.mkdir(parents=True,exist_ok=True)
 runner.atomic_json(a.output,dict(scope='Native interface smoke, not a success evaluation or merged training release',parent_iteration=parent['iteration'],
   actions=26,observations=165,actual_ppo_updates=stats,critic_storage_error=error,object_write_attempts=0,handoff_physics_unchanged=True,controller_state_restore=True))
 print('MERGED_INTERFACE_OK',json.dumps({k:stats[k]['samples'] for k in stats}),flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
