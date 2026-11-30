"""Development proposals only: fixed table XY, localized pregrasp, full rejection ledger."""
from pathlib import Path
import sys,json,hashlib,torch,numpy as np
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parents[1];root=Path('/home/aaa/workspace/DexGym-AR5-SideMove');sys.path[:0]=[str(root),str(root/'scripts/side_move')]
from ar5.lab_model import arm,ACTIVE,ARM_NAMES,contract
from retarget_lab_ready import solve_pose
torch.set_num_threads(4);torch.manual_seed(28112026);src=R/'torque/assets/reset_banks/SideMoveLabTorque-v1.pt';bank=torch.load(src,map_location='cpu',weights_only=False);names=bank['joint_names'];pool=bank['seeds'][0];n=96;levels=[(0,0,0,0),(1,.02,5,.005),(2,.05,10,.01),(3,.10,20,.02),(4,.02,5,.005)];N=n*len(levels);s=pool[torch.arange(N)%len(pool)].clone();old=s.clone();level=torch.arange(5).repeat_interleave(n);uv=2*torch.rand(N,4)-1
# Include signed boundary probes, not just central random draws.
for k in range(5):
 for j in range(8):uv[k*n+j,:3]=torch.tensor([1 if j&(1<<b) else -1 for b in range(3)])
limits=torch.tensor([[v[1],v[1],v[2],v[3]]for v in levels]);delta=uv*limits[level];nominal_box=pool[:,118:121].median(0).values;nominal_table=pool[:,131:134].median(0).values;s[:,131:134]=nominal_table;s[:,133]+=delta[:,3];s[:,118:120]=nominal_box[:2]+delta[:,:2];s[:,120]=s[:,133]+.1+.0625
newrot=Rotation.from_euler('z',delta[:,2].numpy(),degrees=True);oldrot=Rotation.from_quat(old[:,[122,123,124,121]].numpy());D=torch.tensor((newrot*oldrot.inv()).as_matrix(),dtype=torch.float32);quat=torch.tensor(newrot.as_quat(),dtype=torch.float32);s[:,121:125]=quat[:,[3,0,1,2]];s[:,125:131]=0;s[:,46:92]=0
# Localization error affects hand pregrasp only; true box position is independent.
error=torch.zeros(N,4);mask=level==4;error[mask,:3]=(torch.rand(int(mask.sum()),3)*2-1)*.002;error[mask,3]=(torch.rand(int(mask.sum()))*2-1)*1.;E=torch.tensor(Rotation.from_euler('z',error[:,3].numpy(),degrees=True).as_matrix(),dtype=torch.float32);valid=torch.ones(N,dtype=torch.bool);metrics=[]
for i,side in enumerate('LR'):
 ids=[names.index(f'{side}_joint{j}')for j in range(1,8)];kin=arm(side);q=old[:,ids];T,_=kin.fk_jac(q);target=T.clone();target[:,:3,3]=s[:,118:121]+error[:,:3]+(E@D@(T[:,:3,3]-old[:,118:121])[:,:,None]).squeeze(-1);target[:,:3,:3]=E@D@T[:,:3,:3];solved,err,angle=solve_pose(kin,target,q,iterations=160);margin=torch.minimum(solved-kin.lower,kin.upper-solved).amin(-1);ok=(err<.001)&(angle<.01)&(margin>.015);valid&=ok;s[:,ids]=solved;metrics.append(dict(position_error=err,rotation_matrix_error=angle,joint_margin=margin,valid=ok))
for m in contract()['mimic_joints']:s[:,names.index(m['name'])]=s[:,names.index(m['parent'])]*m['mult']+m['offset']
active=[names.index(v)for v in ACTIVE];s[:,92:118]=s[:,active];s[:,99:105]=old[:,99:105];s[:,112:118]=old[:,112:118];s[:,144:158]=s[:,[names.index(v)for v in ARM_NAMES]];s[:,158:172]=0
relative=s[:,118:120]-s[:,131:133];geom=(relative.abs()<torch.tensor([.325-.02,.32-.02])).all(-1);valid&=geom
assert torch.all(s[:,131:133]==nominal_table[:2]);assert torch.max(torch.abs(s[:,120]-s[:,133]-.1625))<1e-6
out=R/'robust-v1';torch.save(dict(states=s,valid=valid,level=level,offset=delta,localization_error=error,source_index=torch.arange(N)%len(pool),joint_names=names,ik_metrics=metrics,geometry_valid=geom,validated=False,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),development_only=True),out/'proposals.pt');summary={str(k):dict(proposed=n,ik_and_geometry_valid=int(valid[level==k].sum()),xy_half_m=levels[k][1],yaw_half_deg=levels[k][2],table_height_half_m=levels[k][3],localization_error=(k==4))for k in range(5)};(out/'proposal-audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
