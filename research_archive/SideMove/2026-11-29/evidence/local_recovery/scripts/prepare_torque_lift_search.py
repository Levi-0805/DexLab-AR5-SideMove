from pathlib import Path
import torch,json,hashlib
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');src=r/'reports/torque-clearance-reorient-insert-cem-v5';b=torch.load(src/'best.pt',weights_only=False);path=src/f"iteration-{b['iteration']}.pt";d=torch.load(path,weights_only=False);winner=int(d['scores'].argmax());parts=[];caseids=[]
for row in d['captured_insert_states']:
 mask=row['indices']//8==winner
 if mask.any():parts.append(row['states'][mask]);caseids+=list((row['indices'][mask]%8).tolist())
states=torch.cat(parts);assert len(states)==5 and len(set(caseids))==5 and states.shape[1]==172 and torch.isfinite(states).all()
out=r/'reports/torque-qualified-insert-v5-bank.pt';torch.save({'states':states,'case_ids':caseids,'physically_validated':True,'qualification':'Original full Insert success, genuine opening history, original age budget; not a complete-task result','source':str(path),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'candidate':winner,'params':b['params'],'object_write_attempts':0},out)
print('QUALIFIED_BANK',out,'distinct_cases',caseids)
p=r/'scripts/search_lift_from_qualified_bank.py';s=p.read_text();s=s.replace("ix=torch.linspace(0,count-1,a.cases+2).long()[1:-1].repeat(a.candidates)","assert a.cases<=count;ix=torch.randperm(count)[:a.cases].repeat(a.candidates)")
s=s.replace('states=[]\n   for step','states=[];frozen=anchor.clone()\n   for step')
s=s.replace("old=env.stage.clone();_,success", "target[~active]=frozen[~active];old=env.stage.clone();_,success")
s=s.replace('physical=under*(.2+.8*side)*air*safe*stable','physical=torch.nan_to_num(under*(.2+.8*side)*air*safe*stable,nan=0.,posinf=0.,neginf=0.)')
s=s.replace('dense+=physical*active;samples+=active;peak=torch.maximum(peak,physical*active)','dense+=torch.where(active,physical,0.);samples+=active;peak=torch.maximum(peak,torch.where(active,physical,0.))')
s=s.replace('dwell=torch.maximum(dwell,env.base.dwell.float()*(old==2))','dwell=torch.maximum(dwell,torch.where(active&(old==2),env.base.dwell.float(),0.))')
s=s.replace("holdwins|=win&(old==3);active&=~(failed|timeout|(win&(old==3)))", "holdwins|=win&(old==3);retired=active&(failed|timeout|(win&(old==3)))\n    if retired.any():frozen[retired]=torch.nan_to_num(env.base.robot.data.joint_pos[retired][:,env.base.ids],nan=0.,posinf=0.,neginf=0.).clamp(env.base.limits[:,0],env.base.limits[:,1])\n    active&=~retired")
p.write_text(s)
