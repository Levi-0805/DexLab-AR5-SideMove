"""Reconstruct measured hand poses using the owning URDF collision hulls."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,torch,struct
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path(__file__).resolve().parents[1];root=R/'Ultra';urdf=root/'.migration-cache/dexgym-lab/assets/robot/lab/robot.urdf';tree=ET.parse(urdf)
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
ck=torch.load(root/'frozen/latest.pt',map_location='cpu',weights_only=False);bank=torch.load(root/'assets/reset_banks/SideMoveJointSideHold-LabNative.pt',map_location='cpu',weights_only=False);names=ck['manifest']['robot_joint_names']
def origin(e):
 T=np.eye(4)
 if e is not None:T[:3,3]=np.fromstring(e.get('xyz','0 0 0'),sep=' ');T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(e.get('rpy','0 0 0'),sep=' ')).as_matrix()
 return T
cache={}
def vertices(mesh):
 name=mesh.get('filename');path=(urdf.parent/name).resolve()
 if not path.exists():path=R/'torque/assets/dexgym_lab/assets/robot/meshes'/Path(name).name
 if path not in cache:
  b=path.read_bytes();count=int.from_bytes(b[80:84],'little');dtype=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')]);v=np.frombuffer(b,dtype,count=count,offset=84)['v'].reshape(-1,3);v=np.unique(v,axis=0);h=ConvexHull(v);cache[path]=(v,h.simplices)
 v,faces=cache[path];scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ');return v*scale,faces
def render(ax,state,title,zoom=False):
 state=state.numpy();q=dict(zip(names,state[:46]));box=state[118:131];boxpos=box[:3];B=np.eye(4);B[:3,3]=boxpos;B[:3,:3]=Rotation.from_quat(box[[4,5,6,3]]).as_matrix()
 joints=list(tree.findall('joint'));children={j.find('child').get('link')for j in joints};roots={l.get('name')for l in tree.findall('link')}-children;trans={name:np.eye(4)for name in roots};pending=joints[:]
 while pending:
  for j in pending[:]:
   parent=j.find('parent').get('link');child=j.find('child').get('link')
   if parent not in trans:continue
   T=origin(j.find('origin'));A=np.eye(4)
   if j.get('type') in ('revolute','continuous'):A[:3,:3]=Rotation.from_rotvec(np.fromstring(j.find('axis').get('xyz'),sep=' ')*q.get(j.get('name'),0.)).as_matrix()
   trans[child]=trans[parent]@T@A;pending.remove(j)
 for link in tree.findall('link'):
  name=link.get('name')
  if '_hand_' not in name or name.endswith('flange') or (zoom and not name.startswith('L_')):continue
  for coll in link.findall('collision'):
   mesh=coll.find('geometry/mesh')
   if mesh is None:continue
   v,f=vertices(mesh);T=trans[name]@origin(coll.find('origin'));world=v@T[:3,:3].T+T[:3,3]-boxpos
   thumb=any(name.endswith(x)for x in ['Link0','Link1','Link13','Link14']);color='#ed9b35' if thumb else '#3c9db8' if name.startswith('L_') else '#c56c83'
   ax.add_collection3d(Poly3DCollection(world[f],facecolor=color,edgecolor='none',alpha=.94))
 h=np.array([.1725,.320,.0625]);v=np.array([[x,y,z]for x in [-1,1]for y in [-1,1]for z in [-1,1]])*h;world=v@B[:3,:3].T;faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]];ax.add_collection3d(Poly3DCollection(world[faces],facecolor='#ae8050',edgecolor='#6b472e',alpha=.18,linewidth=.8))
 for side in ['L'] if zoom else ['L','R']:
  point=trans[f'{side}_hand_base_link'][:3,3]-boxpos;ax.scatter(*point,c='red',s=20)
 ax.set_title(title);ax.set_xlabel('X（m）');ax.set_ylabel('Y（m）');ax.set_zlabel('Z（m）')
 ax.set_xlim(-.22,.22);ax.set_ylim(.18,.46) if zoom else ax.set_ylim(-.48,.48);ax.set_zlim(-.12,.28);ax.set_box_aspect([.44,.28 if zoom else .96,.40]);ax.view_init(elev=17,azim=25 if zoom else 0)
fig=plt.figure(figsize=(13,7));render(fig.add_subplot(121,projection='3d'),ck['bank']['policy'][2,0],'真实插入终态：负腕角，拇指张开');render(fig.add_subplot(122,projection='3d'),bank['seeds'][2,0],'旧抬升库：正腕角，另一套手部姿态')
fig.suptitle('实测关节状态的碰撞体重建：橙色为拇指，红点为掌根',fontsize=14);fig.tight_layout();out=R/'reports/figures';out.mkdir(exist_ok=True);fig.savefig(out/'measured_hand_collision_poses.png',dpi=170);print(out/'measured_hand_collision_poses.png')
