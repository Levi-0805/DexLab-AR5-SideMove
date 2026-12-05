from pathlib import Path
import os,sys,json,hashlib
R=Path('/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/Ultra');O=Path('/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/recording');sys.path[:0]=[str(R),str(R/'scripts/side_move/robust_v4')]
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0'))
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.state import capture
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from ar5.tasks.side_move.robust import evaluation as ev
 from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol
 from align_lift_side_reward import install
 torch.set_num_threads(4);install();torch.manual_seed(20261128)
 saved=torch.load(O/'model.pt',map_location='cpu',weights_only=False);cfg=dict(saved['manifest']['config']);cfg['lab_root']='.migration-cache/dexgym-lab'
 payload,receipt=runner.load_banks(R/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,128,'cuda:0');b=env.base
 model=IndependentBundle(165,env.ready,env.scale,env.initial_std,20261128).to(env.device);model.load_state_dict(saved['model'])
 install_parent_protocol(env,torch.load(R/'artifacts/robust_v4/parent-replay.pt',map_location='cpu',weights_only=False))
 if saved['manifest'].get('gentle_motion'):
  from ar5.tasks.side_move.robust.gentle import install as install_gentle
  install_gentle(env,saved['manifest']['gentle_motion'])
 for policy,ceiling in zip(model.policies,saved['ppo']['noise_ceiling']):policy.noise_ceiling_factor=ceiling
 data=torch.load(R/'artifacts/robust_v4/workspace-v1/development/starts.pt',map_location='cpu',weights_only=False)
 ids=torch.arange(128,device=env.device);all_results={}
 for level in [5,6]:
  mask=torch.tensor([m['level']==level for m in data['metadata']]);domain=dict(states=data['states'][mask],proposals=data['proposals'][mask],canonical=data['canonical'],metadata=[m for m in data['metadata']if m['level']==level],report=data['report'])
  seed=20261128+30000+level;n=len(domain['metadata']);selected=torch.randperm(n,generator=torch.Generator().manual_seed(seed));meta=[domain['metadata'][i]for i in selected.tolist()]
  frames=[];tick=[0];alive=torch.arange(128,device=env.device)<n;wins=torch.zeros(128,dtype=torch.bool,device=env.device);end=torch.full((128,),-1,dtype=torch.long,device=env.device);original_advance=env.advance;original_approach=ev.approach;phase=[-1]
  def record(stage):
   s=env.state();frames.append(dict(tick=tick[0],state=capture(b,ids),stage=stage.cpu().clone(),clearance=s['clearance'].cpu(),alive=alive.cpu().clone()))
  def approach_record(env_,proposed,canonical):
   physics=b.physics
   def wrapped(*args,**kwargs):
    result=physics(*args,**kwargs)
    if tick[0]%5==0:record(torch.full((128,),-1,device=env.device))
    tick[0]+=1;return result
   b.physics=wrapped
   try:valid=original_approach(env_,proposed,canonical)
   finally:b.physics=physics
   alive.logical_and_(valid.to(env.device));end[~alive]=tick[0];return valid
  def advance_record(action):
   stage=env.stage.clone();result=original_advance(action);_,success,failed,timeout,_=result
   final=alive&success&~failed&(stage==3);wins.logical_or_(final)
   finished=alive&(failed|timeout|final);end[finished]=tick[0]
   if tick[0]%5==0 or final.any():record(stage)
   alive.logical_and_(~(failed|timeout|final));tick[0]+=1;return result
  ev.approach=approach_record;env.advance=advance_record
  report=ev.evaluate_domain(env,model,payload,domain,seed,from_home=True)
  ev.approach=original_approach;env.advance=original_advance;end[end<0]=tick[0]-1
  assert int(wins[:n].sum())==report['successes']
  torch.save(dict(frames=frames,metadata=meta,wins=wins[:n].cpu(),end=end[:n].cpu(),report=report,level=level,iteration=saved['iteration']),O/f'traces-{level}.pt')
  all_results[str(level)]=report;print('CAPTURE_DONE',level,report['successes'],report['candidates'],len(frames),flush=True)
 (O/'evaluation.json').write_text(json.dumps(dict(iteration=saved['iteration'],model_sha256=hashlib.sha256((O/'model.pt').read_bytes()).hexdigest(),results=all_results,scope='Local development evaluation; selected clips are illustrative, not a new held-out score'),indent=2))
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
