import torch,json,sys
from pathlib import Path
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127/Ultra');sys.path.insert(0,str(r))
from ar5.tasks.side_move.joint.lab_retarget import lab_arms
p=torch.load(r/'frozen/latest.pt',map_location='cpu',weights_only=False);arms=lab_arms(r/'.migration-cache/dexgym-lab/assets/robot/lab/robot.urdf',margin=.015);torch.set_num_threads(2)
states=p['bank']['policy'][2];ix=torch.linspace(0,len(states)-1,32).long();names=p['manifest']['robot_joint_names'];out={}
for i,(side,sign) in enumerate([('L',-1),('R',1)]):
 q=states[ix][:,[names.index(f'{side}_joint{j}') for j in range(1,8)]];arm=arms[i]
 if i==0:arm.upper[4]=-1.
 T,_=arm.fk_jac(q)
 for z in [.04,.06,.09]:
  goal=T[:,:3,3]+torch.tensor([0.,sign*.010,z]);solved,_=arm.solve(q,goal,T[:,:3,:3],iterations=160);actual,_=arm.fk_jac(solved);pos=(actual[:,:3,3]-goal).norm(-1) if False else (actual[:,:3,3]-goal).norm(dim=-1);angle=torch.acos((((actual[:,:3,:3]*T[:,:3,:3]).sum((-1,-2))-1)/2).clamp(-1,1));out[f'{side}_{z}']=dict(within_2mm_3deg=int(((pos<.002)&(angle<.05236)).sum()),max_error_m=float(pos.max()),max_angle_rad=float(angle.max()),median_target=solved.median(0).values.tolist(),median_start=q.median(0).values.tolist(),max_joint_delta_rad=float((solved-q).abs().max()))
print(json.dumps(out,indent=2));(r.parent/'reports/continuous-negative-lift-ik.json').write_text(json.dumps(out,indent=2))
