from pathlib import Path
import torch,json,numpy as np
from scipy.spatial.transform import Rotation
r=Path(__file__).resolve().parents[1];report={}
for name,path in [('Torque',r/'torque/assets/reset_banks/SideMoveLabTorque-v1.pt'),('Native',r/'Ultra/assets/reset_banks/SideMoveJointSideHold-LabNative.pt')]:
 d=torch.load(path,map_location='cpu',weights_only=False);report[name]={}
 for split in ['seeds','holdout']:
  s=d[split][0].numpy();pos=s[:,118:121];quat=s[:,[122,123,124,121]];angles=Rotation.from_quat(quat).as_euler('xyz',degrees=True);tab=s[:,131:134];rel=pos-tab
  report[name][split]={'count':len(s),'xyz_min_m':pos.min(0).tolist(),'xyz_max_m':pos.max(0).tolist(),'xyz_span_mm':(np.ptp(pos,axis=0)*1000).tolist(),'rpy_min_deg':angles.min(0).tolist(),'rpy_max_deg':angles.max(0).tolist(),'rpy_span_deg':np.ptp(angles,axis=0).tolist(),'box_relative_table_xyz_span_mm':(np.ptp(rel,axis=0)*1000).tolist()}
(r/'reports/initial-pose-domain-randomization-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
