import sys,json,numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom
root=Path(__file__).resolve().parents[2]
stage=Usd.Stage.Open(str((root/'.migration-cache/dexgym-lab/assets/robot/usd/lab/robot_native_compact.usdc').resolve()))
p=stage.GetPrimAtPath('/dexgym_fixed_dual_arm/column/collisions/column/node_STL_BINARY_/mesh')
points=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get());m=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(p));points=points@m[:3,:3]+m[3,:3]
hull=points[:,:2][ConvexHull(points[:,:2]).vertices]
def overlaps(center,yaw):
 c,s=np.cos(yaw),np.sin(yaw);rot=np.array([[c,-s],[s,c]])
 box=np.array([[-.1725,-.32],[.1725,-.32],[.1725,.32],[-.1725,.32]])@rot.T+center[:2]
 axes=[]
 for poly in [box,hull]:
  delta=np.roll(poly,-1,axis=0)-poly;axes.extend(np.c_[-delta[:,1],delta[:,0]])
 for axis in axes:
  a=box@axis;b=hull@axis
  if min(a.max(),b.max())<=max(a.min(),b.min()):return False
 return center[2]-.0625<points[:,2].max() and center[2]+.0625>points[:,2].min()
result=dict(scope='Conservative convex projection against fixed column; geometric diagnosis, no training/evaluation denominators changed',column_hull_xy=hull.tolist(),column_z=[float(points[:,2].min()),float(points[:,2].max())],splits={})
for split in ['train','development']:
 r=json.loads((root/f'outputs/robust_v4/workspace-qualified-{split}/coverage.json').read_text());rows={}
 for level in range(4,10):
  items=[v for v in r['ledger']if v['level']==level];bad=[]
  for v in items:
   dx,dy,yaw,dz=v['offset'];pos=np.array(r['nominal_box'])+np.array([dx,dy,dz])
   if overlaps(pos,np.deg2rad(yaw)):bad.append(v)
  rows[level]=dict(proposed=len(items),accepted=sum(v['accepted']for v in items),column_overlap=len(bad),overlap_rejected=sum(not v['accepted']for v in bad),overlap_accepted=sum(v['accepted']for v in bad))
 result['splits'][split]=rows
out=root/'reports/SideMoveRobustV4/fixed-column-audit.json';out.write_text(json.dumps(result,indent=2));print(json.dumps(result['splits'],indent=2))
