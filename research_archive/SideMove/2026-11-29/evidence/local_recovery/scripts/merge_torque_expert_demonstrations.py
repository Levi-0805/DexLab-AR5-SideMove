"""Aggregate development-only expert labels; keep source family IDs for BC split."""
from pathlib import Path
import argparse,hashlib,torch
p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
parent=torch.load(a.parent,map_location='cpu',weights_only=False);scale=torch.tensor(parent['manifest']['action_scale']);parts=[];sources=[];seed=None;count=None;phase_clock=None
for path in a.inputs:
 d=torch.load(path,map_location='cpu',weights_only=False);obs=d['obs'];action=d['action'].clone();family=d['source_env_id'];stage=obs[:,-4:].argmax(-1);report=d['report'];current=(report['seed'],report['candidates']);assert report.get('development_pool')=='original training seeds'
 if seed is None:seed,count=current;phase_clock=bool(d.get('insert_phase_clock',False))
 assert current==(seed,count) and bool(d.get('insert_phase_clock',False))==phase_clock
 assert obs.shape[1]==193 and action.shape==(len(obs),26) and family.shape==(len(obs),)
 assert len(obs)>100 and torch.isfinite(obs).all() and torch.isfinite(action).all()
 keep=torch.ones(len(obs),dtype=torch.bool)
 if not d.get('expert_labels',False):
  for group in family.unique():
   ix=(family==group).nonzero().flatten();action[ix[:-1]]=obs[ix[1:],52:78]*torch.pi/scale[stage[ix[:-1]]];keep[ix[-1]]=False
 parts.append((obs[keep],action[keep],family[keep]));sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=int(keep.sum()),original_report=report))
a.output.parent.mkdir(exist_ok=True,parents=True);out=dict(obs=torch.cat([x[0]for x in parts]),action=torch.cat([x[1]for x in parts]),source_env_id=torch.cat([x[2]for x in parts]),expert_labels=True,insert_phase_clock=phase_clock,label_note='Expert labels; original reference labels recovered from next clamped motor targets; DAgger labels remain expert targets, never executed blend',report=dict(kind='Aggregated development demonstrations; no combined policy success claim',seed=seed,candidates=count,development_pool='original training seeds',sources=sources));torch.save(out,a.output);print('MERGED_EXPERT_FRAMES',len(out['obs']),'FAMILIES',len(out['source_env_id'].unique()))
