"""Measure nominal support TCP from genuine long-finger bottom contacts."""
import argparse,sys,os,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--profile',choices=['Ultra','torque'],default='Ultra')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));a.output.parent.mkdir(parents=True,exist_ok=True)
if a.profile=='torque':os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
app=AppLauncher(a)
try:
 import torch
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.bootstrap import guards
 from ar5.tasks.side_move.stage1_probe.scene import contact_points
 ck=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);cfg=ck['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);n=64
 if a.profile=='Ultra':env,payload,_=runner.setup_environment(cfg,payload,n,a.device)
 else:env=JointEnv(n,a.device,cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 samples=[]
 for k in ([2,2] if a.profile=='Ultra' else [1,2]):
  count=int(ck['bank']['policy_count'][k]);ix=torch.linspace(0,count-1,32).long();samples.append(ck['bank']['policy'][k,ix])
 ids=torch.arange(n,device=env.device);env.restore(torch.cat(samples),ids,torch.full_like(ids,2));_,attempted=guards(env)
 for _ in range(2):env.base.physics()
 b=env.base;s=env.state();points,forces=contact_points(b.scene['box_contact'],n,b.physics_dt)
 local=torch.einsum('nfwi,nij->nfwj',points-b.box.data.root_pos_w[:,None,None],s['R']);fl=torch.einsum('nfwi,nij->nfwj',forces,s['R'])
 mask=((local[...,2]+.0625).abs()<.014)&(local[...,0].abs()<.185)&(local[...,1].abs()<.333)&(fl[...,2]>.25*forces.norm(dim=-1))
 up=torch.where(mask,forces[...,2].clamp_min(0),0.);rows=[]
 for side in (0,1):
  sl=slice(side*17+5,side*17+17);weights=up[:,sl];load=weights.sum((1,2));point=(points[:,sl]*weights[...,None]).sum((1,2))/load[:,None].clamp_min(.001)
  offset=torch.einsum('ni,nij->nj',point-b.robot.data.body_pos_w[:,b.palm_ids[side]],s['palm_R'][:,side])
  eligible=load>.02*s['weight']
  if a.profile=='torque':eligible &= (ids>=32) if side==0 else (ids<32)
  assert eligible.sum()>=4,('insufficient measured support contacts',side,int(eligible.sum()))
  values=offset[eligible];rows.append(dict(side=['L','R'][side],nominal_local_m=values.median(0).values.tolist(),valid_contacts=int(eligible.sum()),median_load_N=float(load[eligible].median()),local_min_m=values.min(0).values.tolist(),local_max_m=values.max(0).values.tolist()))
 result=dict(profile=a.profile,source='Measured long-finger bottom-normal contacts in baseline predecessor states',offsets=rows,object_write_attempts=len(attempted));a.output.write_text(json.dumps(result,indent=2));print('SUPPORT_TCP',json.dumps(result),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
