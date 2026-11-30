"""Retarget unused ORIGINAL holdout Push proposals with the original lab recipe.
CPU only. No policy-based filtering. Native qualification is still required.
"""
from pathlib import Path
import sys,json,hashlib,torch
R=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');root=Path('/home/aaa/workspace/DexGym-AR5-SideMove');sys.path[:0]=[str(root),str(root/'scripts/side_move')]
from ar5.lab_model import arm,ACTIVE,ARM_NAMES,contract
from retarget_lab_ready import legacy_arm,solve_pose
torch.set_num_threads(4);torch.manual_seed(271128)
original=torch.load(R/'torque/assets/reset_banks/SideMoveLabTorque-v1.pt',map_location='cpu',weights_only=False);src=root/'assets/reset_banks/SideMoveJointSideHold-v2.pt';assert hashlib.sha256(src.read_bytes()).hexdigest()==original['provenance']['source_sha256'];old=torch.load(src,map_location='cpu',weights_only=False);used=original['provenance']['source_indices']['holdout'][0];remaining=torch.arange(len(old['holdout'][0]));remaining=remaining[~torch.isin(remaining,used)];remaining=remaining[torch.randperm(len(remaining))];s=old['holdout'][0,remaining];names=[n.replace('_B06_','_hand_')for n in old['joint_names']];active=[names.index(n)for n in ACTIVE];armids=[[names.index(f'{side}_joint{i}')for i in range(1,8)]for side in 'LR'];ready=json.loads((root/'configs/SideMoveLabReady.json').read_text())['ready'][0];q=s[:,:46].clone();valid=torch.ones(len(q),dtype=torch.bool);errors=[]
for i,side in enumerate('LR'):
 oldarm=legacy_arm(side,'cpu');newarm=arm(side,'cpu');T,_=oldarm.fk_jac(q[:,armids[i]]);seed=torch.tensor(ready[i*13:i*13+7]).expand(len(q),7);solved,error,angle=solve_pose(newarm,T,seed,iterations=100);margin=torch.minimum(solved-newarm.lower,newarm.upper-solved).amin(-1);valid&=(error<.001)&(angle<.01)&(margin>.015);q[:,armids[i]]=solved;errors.append({'max_position_error':float(error.max()),'max_angle':float(angle.max())})
for m in contract()['mimic_joints']:q[:,names.index(m['name'])]=q[:,names.index(m['parent'])]*m['mult']+m['offset']
target=q[:,active].clone();target[:,7:13]=s[:,99:105];target[:,20:26]=s[:,112:118];box=s[:,118:131].clone();box[:,7:]=0;servo=torch.cat((q[:,[names.index(n)for n in ARM_NAMES]],torch.zeros(len(q),14)),-1);states=torch.cat((q,torch.zeros_like(q),target,box,s[:,131:138],s[:,138:144],servo),-1)
assert not torch.isin(remaining[valid],used).any();out=R/'artifacts/torque-reserved-push-proposals.pt';torch.save({'states':states[valid],'source_indices':remaining[valid],'excluded_existing_holdout_indices':used,'joint_names':names,'validated':False,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'recipe':'Original prepare_lab_candidates stage0, unchanged geometry/limits/hand targets; source holdout rows unused by previous64-case diagnostic'},out)
(R/'reports/torque-reserved-proposal-audit.json').write_text(json.dumps({'count':int(valid.sum()),'old_holdout_count':len(old['holdout'][0]),'excluded_used_holdout_count':len(used),'source_indices':remaining[valid].tolist(),'ik_diagnostics':errors,'native_qualification_pending':True,'policy_evaluation_not_performed':True},indent=2));print('Reserved proposals',int(valid.sum()),'of',len(remaining))
