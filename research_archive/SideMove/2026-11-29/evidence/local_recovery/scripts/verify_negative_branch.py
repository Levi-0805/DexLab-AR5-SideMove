import torch,json,sys
from pathlib import Path
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127/Ultra');sys.path.insert(0,str(r))
from ar5.tasks.side_move.joint.lab_retarget import lab_arms
p=torch.load(r/'frozen/latest.pt',map_location='cpu',weights_only=False);arms=lab_arms(r/'.migration-cache/dexgym-lab/assets/robot/lab/robot.urdf',margin=.03);torch.set_num_threads(2)
actual=p['bank']['policy'][2];ix=torch.linspace(0,len(actual)-1,32).long();names=p['manifest']['robot_joint_names'];q=actual[ix][:,[names.index(f'L_joint{i}') for i in range(1,8)]]
a=arms[0];a.upper[4]=-1.0
results={}
for stage in [2,3]:
 ref=torch.tensor(p['manifest']['ready'][stage][:7])[None];T,_=a.fk_jac(ref);best=None
 for seed in [q,q.mean(0,keepdim=True).repeat(32,1),torch.tensor([[2.,-1.6,-1.7,2.,-2.8,-.5,.0]]).repeat(32,1)]:
  solved,_=a.solve(seed,T[:,:3,3].repeat(32,1),T[:,:3,:3].repeat(32,1,1),iterations=180)
  out,_=a.fk_jac(solved);pos=(out[:,:3,3]-T[:,:3,3]).norm(dim=-1);ang=torch.acos((((out[:,:3,:3]*T[:,:3,:3]).sum((-1,-2))-1)/2).clamp(-1,1));cost=pos+.1*ang
  i=cost.argmin()
  if best is None or cost[i]<best[0]:best=(float(cost[i]),solved[i].tolist(),float(pos[i]),float(ang[i]))
 results[stage]=dict(cost=best[0],negative_branch_reference=best[1],position_error_m=best[2],rotation_error_rad=best[3],positive_reference=ref[0].tolist(),delta=(torch.tensor(best[1])-ref[0]).tolist())
print(json.dumps(results,indent=2));(r.parent/'reports/negative-branch-ik.json').write_text(json.dumps(results,indent=2))
