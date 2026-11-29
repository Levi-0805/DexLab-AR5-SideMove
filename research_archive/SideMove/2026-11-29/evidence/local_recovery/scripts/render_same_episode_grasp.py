"""Orthographic collision-body projections of captured SAME-episode states."""
from pathlib import Path
import torch,numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
R=Path(__file__).resolve().parents[1]
# Reuse owning URDF and raw collision mesh readers; do not execute its plot code.
source=(R/'scripts/render_hand_collision_geometry.py').read_text().split('fig=plt.figure')[0]
# Functions use their globals, so execute consistently in one shared dictionary.
g=dict(__file__=str(R/'scripts/render_hand_collision_geometry.py'));exec(compile(source,'geometry_helpers','exec'),g,g)
tree,origin,vertices,names=g['tree'],g['origin'],g['vertices'],g['names']
diag=R/'reports/bc-native-realchain-v1/closed-loop-development/chain-diagnostics';tr=np.load(diag/'trace.npz');win=tr['alive']&tr['success']&~tr['failed']&(tr['stage']==3);where=np.argwhere(win);t,env_id=map(int,where[0]);ck=torch.load(diag/'first-full-success.pt',map_location='cpu',weights_only=False);final=ck['states'][0].numpy();bank=torch.load(R/'Ultra/assets/reset_banks/SideMoveJointSideHold-LabNative.pt',map_location='cpu',weights_only=False);ix=torch.randperm(len(bank['holdout'][0]),generator=torch.Generator().manual_seed(20461116))[:256];initial=bank['holdout'][0,ix[env_id]].numpy();tabletop=initial[133]+.10;offset=np.array([initial[118],initial[119],tabletop])
def transforms(state):
 q=dict(zip(names,state[:46]));joints=list(tree.findall('joint'));children={j.find('child').get('link')for j in joints};roots={l.get('name')for l in tree.findall('link')}-children;trans={name:np.eye(4)for name in roots};pending=joints[:]
 while pending:
  for j in pending[:]:
   parent=j.find('parent').get('link');child=j.find('child').get('link')
   if parent not in trans:continue
   T=origin(j.find('origin'));A=np.eye(4)
   if j.get('type')in('revolute','continuous'):A[:3,:3]=Rotation.from_rotvec(np.fromstring(j.find('axis').get('xyz'),sep=' ')*q.get(j.get('name'),0.)).as_matrix()
   trans[child]=trans[parent]@T@A;pending.remove(j)
 return trans
def panel(ax,state,title):
 trans=transforms(state);panel_offset=np.array([state[118],state[119],tabletop])
 for link in tree.findall('link'):
  name=link.get('name')
  if '_hand_'not in name or name.endswith('flange'):continue
  for coll in link.findall('collision'):
   mesh=coll.find('geometry/mesh')
   if mesh is None:continue
   v,_=vertices(mesh);T=trans[name]@origin(coll.find('origin'));v=v@T[:3,:3].T+T[:3,3]-panel_offset;p=v[:,1:3];h=ConvexHull(p);thumb=any(name.endswith(x)for x in ['Link0','Link1','Link13','Link14']);color='#ed9b35'if thumb else '#328eac'if name.startswith('L_')else '#bd647c';ax.add_patch(Polygon(p[h.vertices],facecolor=color,edgecolor='white',linewidth=.3,alpha=.8))
 B=Rotation.from_quat(state[[122,123,124,121]]).as_matrix();v=np.array([[x,y,z]for x in [-.1725,.1725]for y in [-.32,.32]for z in [-.0625,.0625]])@B.T+state[118:121]-panel_offset;p=v[:,1:3];h=ConvexHull(p);ax.add_patch(Polygon(p[h.vertices],facecolor='#c09a68',edgecolor='#604329',alpha=.35));ty=state[132]-panel_offset[1];ax.plot([ty-.32,ty+.32],[0,0],color='#616971',lw=5,label='桌面');ax.axhline(.035,color='#75828b',linestyle=':',lw=1);ax.set_aspect('equal');ax.set_xlim(-.5,.5);ax.set_ylim(-.06,.44);ax.set_xlabel('Y，相对当前箱心（m）');ax.set_ylabel('Z，相对桌面（m）');ax.grid(alpha=.15);ax.set_title(title);return float(v[:,2].min())
fig,axes=plt.subplots(1,2,figsize=(12,4.5));panel(axes[0],initial,'同一回合：原始推送起点');clearance=panel(axes[1],final,'同一回合：网络完成抬升与3秒保持');fig.suptitle('仿真捕获状态的碰撞体投影：左手蓝色、右手红色、拇指橙色',fontsize=12);fig.text(.5,.01,f'开发集同回合成功示例，横向按各自箱心居中；碰撞体投影，非渲染截图。最终整箱最低点离桌 {clearance*1000:.1f} mm；原始门槛35mm。',ha='center',fontsize=9);fig.tight_layout(rect=[0,.05,1,.92]);fig.savefig(R/'reports/figures/same_episode_before_after.png',dpi=180);print('Same episode',env_id,'step',t,'clearance_mm',clearance*1000)
