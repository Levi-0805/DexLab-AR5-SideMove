"""Versioned development bank from measured predecessor and successful physics.

It stays explicitly NOT physics-qualified until reset replay is completed.
"""
from pathlib import Path
import torch,json,hashlib
R=Path(__file__).resolve().parents[1];root=R/'Ultra';out=R/'artifacts';out.mkdir(exist_ok=True)
parent=torch.load(root/'frozen/latest.pt',map_location='cpu',weights_only=False)
p=torch.load(root/'assets/reset_banks/SideMoveJointSideHold-LabNative.pt',map_location='cpu',weights_only=False)
bank=parent['bank'];count=int(bank['policy_count'][2]);actual=bank['policy'][2,:count]
sources=['continuous-negative-lift-probe','continuous-negative-wide-grip','continuous-negative-force-balance']
lift=[];hold=[];provenance=[]
for name in sources:
 path=R/'reports'/name/'physical-states.pt';data=torch.load(path,map_location='cpu',weights_only=False)
 lift.extend(x['states'] for x in data['lift_states']);hold.extend(x['states'] for x in data['hold_states'])
 provenance.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
lift=torch.unique(torch.cat(lift),dim=0);hold=torch.unique(torch.cat(hold),dim=0)
assert len(lift) and len(hold)
physical=torch.load(R/'reports/continuous-negative-force-balance/physical-states.pt',map_location='cpu',weights_only=False)
# Group20: no right inward pressure, +10mm left, unchanged hand targets.
ready=physical['lifted'][20*32:21*32].median(0).values
newready=torch.as_tensor(p['stage_ready']).clone();newready[2]=ready;newready[3]=ready
p['stage_ready']=newready;p['holding_ready']=ready.tolist()
generator=torch.Generator().manual_seed(20261127);order=torch.randperm(len(actual),generator=generator)
train=actual[order[:6144]];validation=actual[order[6144:]]
seed_count=p['seeds'].shape[1];held_count=p['holdout'].shape[1]
p['seeds']=p['seeds'].clone();p['holdout']=p['holdout'].clone();p['groups']=p['groups'].clone();p['holdout_groups']=p['holdout_groups'].clone()
p['seeds'][2]=train[torch.arange(seed_count)%len(train)];p['seeds'][3]=hold[torch.arange(seed_count)%len(hold)]
p['holdout'][2]=validation[torch.arange(held_count)%len(validation)]
# These are development holding starts, not an independent validation cohort.
p['holdout'][3]=lift[torch.arange(held_count)%len(lift)]
p['groups'][2:]=1;p['holdout_groups'][2:]=1
p['physics_validated']=False
p['recovery_provenance']=dict(version='negative-branch-development-v1',parent_checkpoint_sha256=hashlib.sha256((root/'frozen/latest.pt').read_bytes()).hexdigest(),sources=provenance,insert_training_unique=len(train),insert_validation_unique=len(validation),lift_endpoints_unique=len(lift),held_endpoints_unique=len(hold),holding_development_overlap=True,final_confirmation='Original Push held-out starts; full chain, no resets, original gates. Independent confirmation is mandatory before deployment.')
path=out/'SideMoveNegativeBranch-development-v1.pt';torch.save(p,path)
receipt=dict(bank_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),physics_validated=False,recovery=p['recovery_provenance'])
path.with_suffix('.json').write_text(json.dumps(receipt,indent=2))
cfg=dict(parent['manifest']['config']);cfg.update(bank_path=str(path),requires_physics_validated_inputs=False,recovery_bank='development-v1; not production-qualified')
(out/'negative-branch-config.json').write_text(json.dumps(cfg,indent=2))
print(json.dumps({'bank':str(path),'lift_unique':len(lift),'hold_unique':len(hold),'ready':ready.tolist()},indent=2))
