from pathlib import Path
import torch,sys,json
from scipy.spatial.transform import Rotation
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'Ultra'));from ar5.tasks.side_move.joint.lab_retarget import lab_arms
torch.set_num_threads(2);d=torch.load(r/'reports/torque-qualified-carrier-insert-cem-v4/iteration-0.pt',map_location='cpu',weights_only=False);winner=int(d['scores'].argmax());print('BestScore',float(d['scores'][winner]),'params',d['params'][winner].tolist());names=torch.load(r/'Ultra/frozen/latest.pt',map_location='cpu',weights_only=False)['manifest']['robot_joint_names'];arm=lab_arms(r/'torque/assets/dexgym_lab/assets/robot/lab/robot.urdf',margin=.01)[0];rows=[]
for frame in d['frames']:
 mask=frame['alive'];w=frame['weight'];den=mask.sum().clamp_min(1);states=frame['states'];B=torch.tensor(Rotation.from_quat(states[:,[122,123,124,121]].numpy()).as_matrix(),dtype=torch.float32);q=states[:,[names.index(f'L_joint{j}')for j in range(1,8)]];T,_=arm.fk_jac(q);local=(B.transpose(1,2)@(T[:,:3,3]-states[:,118:121])[:,:,None]).squeeze(-1)
 row=dict(step=frame['step'],alive=int(mask.sum()),left_under_pass=float(((frame['bottom'][:,0]>.07*w)&mask).sum()/den),right_under_pass=float(((frame['bottom'][:,1]>.10*w)&mask).sum()/den),left_max_N=float(frame['bottom'][mask,0].max())if mask.any()else 0,body_safe=float(((frame['body']<2)&mask).sum()/den),hand_table_safe=float(((frame['hand_table'].sum(-1)<3)&mask).sum()/den),left_root_y=float(local[mask,1].mean())if mask.any()else 0,left_root_z=float(local[mask,2].mean())if mask.any()else 0,right_down=float(frame['right_down'][mask].mean())if mask.any()else 0);rows.append(row)
print(json.dumps(rows,indent=2));(r/'reports/torque-v4-actual-contact-analysis.json').write_text(json.dumps(rows,indent=2))
