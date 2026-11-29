from pathlib import Path
import sys,torch,json
from scipy.spatial.transform import Rotation
root=Path('/home/aaa/workspace/DexGym-AR5-SideMove');sys.path[:0]=[str(root),str(root/'scripts/side_move')]
from ar5.lab_model import arm,ARM_NAMES,ACTIVE,contract
from retarget_lab_ready import solve_pose
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127/robust-v1');p=torch.load(r/'proposals.pt',map_location='cpu',weights_only=False);source=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127/torque/assets/reset_banks/SideMoveLabTorque-v1.pt');pool=torch.load(source,map_location='cpu',weights_only=False)['seeds'][0];old=pool[p['source_index']].clone();s=p['states'].clone();names=p['joint_names'];N=len(s);torch.set_num_threads(4)
D=torch.tensor((Rotation.from_euler('z',p['offset'][:,2].numpy(),degrees=True)*Rotation.from_quat(old[:,[122,123,124,121]].numpy()).inv()).as_matrix(),dtype=torch.float32)
E=torch.tensor(Rotation.from_euler('z',p['localization_error'][:,3].numpy(),degrees=True).as_matrix(),dtype=torch.float32)
ids=[names.index(f'R_joint{j}')for j in range(1,8)];kin=arm('R');q=old[:,ids];T,_=kin.fk_jac(q);target=T.clone()
target[:,:3,3]=s[:,118:121]+p['localization_error'][:,:3]+(E@D@(T[:,:3,3]-old[:,118:121])[:,:,None]).squeeze(-1);target[:,:3,:3]=E@D@T[:,:3,:3]
# Keep the original safe receiver waiting offset relative to the fixed table.
# The pushing hand remains conditioned on box pose; no object pose is changed.
old_y=target[:,1,3].clone();table_waiting_y=s[:,132]+(T[:,1,3]-old[:,132]);target[:,1,3]=torch.minimum(target[:,1,3],table_waiting_y)
solved,err,angle=solve_pose(kin,target,q,iterations=160);margin=torch.minimum(solved-kin.lower,kin.upper-solved).amin(-1);ok=(err<.001)&(angle<.01)&(margin>.015)
s[:,ids]=solved
for m in contract()['mimic_joints']:s[:,names.index(m['name'])]=s[:,names.index(m['parent'])]*m['mult']+m['offset']
active=[names.index(n)for n in ACTIVE];s[:,92:118]=s[:,active];s[:,99:105]=old[:,99:105];s[:,112:118]=old[:,112:118];s[:,144:158]=s[:,[names.index(v)for v in ARM_NAMES]];s[:,158:172]=0
p=dict(p,states=s,valid=p['ik_metrics'][0]['valid']&ok&p['geometry_valid'],ik_metrics=[p['ik_metrics'][0],dict(position_error=err,rotation_matrix_error=angle,joint_margin=margin,valid=ok)],diagnostic_only=True,receiver_table_aware=True,receiver_y_adjustment_m=target[:,1,3]-old_y)
a=r/'receiver-waiting-counterfactual';a.mkdir(exist_ok=True);torch.save(p,a/'proposals.pt')
print(json.dumps({k:dict(original_IK=int(((torch.load(r/'proposals.pt',map_location='cpu',weights_only=False)['valid'])&(p['level']==k)).sum()),changed_IK=int((p['valid']&(p['level']==k)).sum()))for k in range(5)}))
