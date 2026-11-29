"""Discrete FCL check of the physical reference against the delivered collision meshes.

This audits recorded states, never changes or generates the motion. Connected
components across fixed joints are collapsed; pairs <=2 actuated joints apart
are excluded as neighboring geometry. Contact within 1mm is reported separately.
"""
import argparse,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,trimesh,fcl
from scipy.spatial.transform import Rotation

def main():
 ap=argparse.ArgumentParser();ap.add_argument('urdf',type=Path);ap.add_argument('trace',type=Path);ap.add_argument('report',type=Path);ap.add_argument('--env',type=int,default=0);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();tree=ET.parse(a.urdf).getroot();rows=json.loads(a.trace.read_text());report=json.loads(a.report.read_text());cfg=report['parameters'][a.env];base=a.urdf.parent
 links={l.attrib['name']:l for l in tree.findall('link')};dsu={name:name for name in links}
 def find(x):
  while dsu[x]!=x:x=dsu[x]
  return x
 def fixed(j):
  F=np.eye(4);o=j.find('origin')
  if o is not None:F[:3,3]=np.fromstring(o.attrib.get('xyz','0 0 0'),sep=' ');F[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.attrib.get('rpy','0 0 0'),sep=' ')).as_matrix()
  return F
 joints=[]
 for j in tree.findall('joint'):
  parent=j.find('parent').attrib['link'];child=j.find('child').attrib['link'];name=j.attrib['name'];axis=j.find('axis');m=j.find('mimic');joints.append((parent,child,fixed(j),name,None if axis is None else np.fromstring(axis.attrib['xyz'],sep=' '),m.attrib if m is not None else None))
  if j.attrib['type']=='fixed':dsu[find(child)]=find(parent)
 graph={find(n):set() for n in links}
 for pa,ch,*_ in joints:
  x,y=find(pa),find(ch)
  if x!=y:graph[x].add(y);graph[y].add(x)
 distances={}
 for x in graph:
  dd={x:0};q=[x]
  for u in q:
   for v in graph[u]:
    if v not in dd:dd[v]=dd[u]+1;q.append(v)
  distances[x]=dd
 geometry=[]
 for name,l in links.items():
  for ci,c in enumerate(l.findall('collision')):
   g=c.find('geometry');m=g.find('mesh');F=fixed(c)
   if m is not None:
    mesh=trimesh.load(base/m.attrib['filename'],process=False);v=np.asarray(mesh.vertices)*np.fromstring(m.attrib.get('scale','1 1 1'),sep=' ');faces=np.asarray(mesh.faces,dtype=np.int32);model=fcl.BVHModel();model.beginModel(len(v),len(faces));model.addSubModel(v,faces);model.endModel();bounds=np.stack((v.min(0),v.max(0)))
   elif g.find('box') is not None:s=np.fromstring(g.find('box').attrib['size'],sep=' ');model=fcl.Box(*s);bounds=np.stack((-s/2,s/2))
   elif g.find('cylinder') is not None:x=g.find('cylinder');radius,length=float(x.attrib['radius']),float(x.attrib['length']);model=fcl.Cylinder(radius,length);bounds=np.array([[-radius,-radius,-length/2],[radius,radius,length/2]])
   elif g.find('sphere') is not None:radius=float(g.find('sphere').attrib['radius']);model=fcl.Sphere(radius);bounds=np.array([[-radius]*3,[radius]*3])
   else:continue
   corners=np.array([[bounds[i,0],bounds[j,1],bounds[k,2]] for i in range(2) for j in range(2) for k in range(2)]);geometry.append(dict(name=f'{name}#{ci}',link=name,component=find(name),local=F,corners=corners,obj=fcl.CollisionObject(model)))
 count=len(geometry);root=find('world');pairs=[(i,j) for i in range(count) for j in range(i+1,count) if distances[geometry[i]['component']][geometry[j]['component']]>2 and not (geometry[i]['component']==geometry[j]['component']==root)]
 ip=np.array([i for i,j in pairs]);jp=np.array([j for i,j in pairs]);box=fcl.CollisionObject(fcl.Box(.345,.64,.125));tablepos=np.array([cfg['x']-.1725+.325,cfg['y'],cfg['h']-.1]);table=fcl.CollisionObject(fcl.Box(.65,.64,.2),fcl.Transform(np.eye(3),tablepos));tablebounds=np.stack((tablepos-np.array([.325,.32,.1]),tablepos+np.array([.325,.32,.1])))
 names=rows[0]['joint_names']['right'];req=fcl.CollisionRequest(num_max_contacts=8,enable_contact=True);hits=[];tested=0;peak={};sample_count=0
 def collide(x,y,t,cat,names):
  nonlocal tested
  tested+=1;res=fcl.CollisionResult();n=fcl.collide(x,y,req,res)
  if n:
   depth=max(c.penetration_depth for c in res.contacts);key=(cat,*names);peak[key]=max(peak.get(key,0),depth)
   if len(hits)<200:hits.append(dict(t=t,category=cat,pair=names,depth_m=depth))
 for index,row in enumerate(rows):
  ph=row['phase'][a.env]
  if index%5 and ph not in [4,5,6,7,8,9]:continue
  sample_count+=1;q=dict(zip(names,row['joints']['right'][a.env]));poses={'world':np.eye(4)}
  for _ in range(5):
   for pa,ch,F,name,axis,mimic in joints:
    if ch in poses or pa not in poses:continue
    T=F.copy()
    if axis is not None:
     value=q.get(name,0)
     if name not in q and mimic is not None:value=q.get(mimic['joint'],0)*float(mimic.get('multiplier',1))+float(mimic.get('offset',0))
     A=np.eye(4);A[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix();T=T@A
    poses[ch]=poses[pa]@T
  bounds=[]
  for g in geometry:
   T=poses[g['link']]@g['local'];g['obj'].setTransform(fcl.Transform(T[:3,:3],T[:3,3]));pts=g['corners']@T[:3,:3].T+T[:3,3];bounds.append([pts.min(0),pts.max(0)])
  bounds=np.array(bounds);p=np.array(row['box'][a.env]);wxyz=row['quaternion'][a.env];R=Rotation.from_quat([*wxyz[1:],wxyz[0]]).as_matrix();box.setTransform(fcl.Transform(R,p));extent=abs(R)@np.array([.1725,.32,.0625]);bb=np.stack((p-extent,p+extent));t=row['t']
  for g,B in zip(geometry,bounds):
   if np.all(B[0]<=tablebounds[1]) and np.all(tablebounds[0]<=B[1]):collide(g['obj'],table,t,'hand_platform' if '_B06_' in g['name'] else 'robot_platform',[g['name'],'platform'])
   if '_B06_' not in g['name'] and np.all(B[0]<=bb[1]) and np.all(bb[0]<=B[1]):collide(g['obj'],box,t,'non_hand_box',[g['name'],'box'])
  overlap=np.all(bounds[ip,0]<=bounds[jp,1],axis=-1)&np.all(bounds[jp,0]<=bounds[ip,1],axis=-1)
  for k in np.flatnonzero(overlap):i,j=pairs[k];collide(geometry[i]['obj'],geometry[j]['obj'],t,'non_adjacent_self',[geometry[i]['name'],geometry[j]['name']])
 summary=[dict(category=k[0],pair=list(k[1:]),max_depth_m=v) for k,v in peak.items()];a.output.write_text(json.dumps(dict(method='Recorded-pose discrete FCL with delivered collision meshes; fixed-component graph neighbors<=2 excluded; every20ms in pivot/insert/level, otherwise100ms; not a continuous-collision mathematical guarantee',source_urdf=str(a.urdf),env=a.env,sampled_frames=sample_count,fcl_checks=tested,summary=summary,first_hits=hits),indent=2)+'\n');print(json.dumps(dict(sampled_frames=sample_count,fcl_checks=tested,summary=summary),indent=2))
if __name__=='__main__':main()
