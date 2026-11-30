from pathlib import Path
import json,torch,numpy as np
from scipy.spatial.transform import Rotation
r=Path(__file__).resolve().parents[1];d=torch.load(r/'Ultra/assets/reset_banks/SideMoveJointSideHold-LabNative.pt',map_location='cpu',weights_only=False);out={'reference':'SideMove task README: table top550mm; box345x640x125mm','nominal_mm':{'table_center':450,'table_thickness':200,'table_top':550,'box_center':612.5,'box_bottom':550,'box_top':675}}
for split in ['seeds','holdout']:
 s=d[split][0].numpy();rot=Rotation.from_quat(s[:,[122,123,124,121]]).as_matrix();half=np.array([.1725,.32,.0625]);extent=(np.abs(rot[:,2,:])*half).sum(-1);top=s[:,133]+.1;bottom=s[:,120]-extent;gap=bottom-top;out[split]={'count':len(s),'table_top_mm':[float(top.min()*1000),float(top.max()*1000)],'box_center_mm':[float(s[:,120].min()*1000),float(s[:,120].max()*1000)],'lowest_corner_gap_mm':[float(gap.min()*1000),float(gap.max()*1000)],'abs_gap_over_1mm':int((abs(gap)>.001).sum())}
frames=torch.load(r/'reports/native-video-5073/recorded-physics.pt',map_location='cpu',weights_only=False);start=frames[0]['state'].numpy();rot=Rotation.from_quat(start[:,[122,123,124,121]]).as_matrix();gap=start[:,120]-(abs(rot[:,2,:])*np.array([.1725,.32,.0625])).sum(-1)-(start[:,133]+.1);out['video_batch_first_control_step']={'count':len(start),'gap_mm_range':[float(gap.min()*1000),float(gap.max()*1000)],'note':'First captured frame is after one control advance, not an untouched reset state'}
(r/'reports/third-version-box-height-audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
