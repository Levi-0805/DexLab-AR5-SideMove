import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('trace',type=Path);a=p.parse_args()
d=np.load(a.trace);w=d['weight'];b=d['bottom_load'];active=d['alive']
pred={'left_bottom':b[...,0]>.07*w,'right_bottom':b[...,1]>.07*w,'bottom_sum':b.sum(-1)>.60*w,'long_fingers':(d['finger_count']>=1).all(-1),'left_side':d['side_support_load'][...,0]>.015*w,'right_side':d['side_support_load'][...,1]>.015*w,'clearance':d['clearance']>.035,'table_unloaded':d['platform_load']<.05*w,'xy':d['xy_drift']<.22,'height':abs(d['height_error'])<.15,'tilt':d['tilt']<.35,'yaw':abs(d['yaw_error'])<.60,'speed':d['speed']<.12,'spin':d['spin']<.7,'body_collision':d['body_force']<2,'arm_table_collision':d['arm_table_force']<2,'hand_table_collision':d['hand_table_force'].sum(-1)<3}
out={'conditions':{k:dict(pass_fraction=float(v[active].mean()),ever_pass_candidates=int((v&active).any(0).sum()),last_50_pass_fraction=float(v[-50:].mean())) for k,v in pred.items()},'max_dwell':int(d['dwell'][active].max()),'motion_pass_fraction':float(d['motion_gate'][active].mean()),'full_gate_fraction':float(d['gate'][active].mean()),'last50_means':{k:d[k][-50:].mean(axis=(0,1)).tolist() for k in ['palm_load','thumb_side_load','bottom_load','palm_gap','speed','spin','clearance','height_error']}}
for i in range(8):
 subset=np.arange(active.shape[1])%8==i
 out.setdefault('offset_groups',[]).append(dict(inward_mm=40*i/7,candidates=int(subset.sum()),successes=int((d['success'][:,subset]&active[:,subset]&~d['failed'][:,subset]).any(0).sum()),max_dwell=int(d['dwell'][:,subset][active[:,subset]].max()),left_side_fraction=float(pred['left_side'][:,subset][active[:,subset]].mean()),left_gap_last=float(d['palm_gap'][-1,subset,0].mean())))
a.trace.with_name('analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
