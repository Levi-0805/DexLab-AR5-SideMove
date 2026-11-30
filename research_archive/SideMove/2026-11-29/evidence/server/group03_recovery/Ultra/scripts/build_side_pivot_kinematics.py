"""Export kinematic transforms, axes and joint limits from the delivered URDF."""
import argparse,json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def main():
 p=argparse.ArgumentParser();p.add_argument('urdf',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();tree=ET.parse(a.urdf).getroot();links={x.attrib['name']:x for x in tree.findall('link')};parents={x.find('child').attrib['link']:x for x in tree.findall('joint')}
 def transform(j):
  o=j.find('origin');T=np.eye(4)
  if o is not None:T[:3,3]=np.fromstring(o.attrib.get('xyz','0 0 0'),sep=' ');T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.attrib.get('rpy','0 0 0'),sep=' ')).as_matrix()
  return T
 def chain(link):
  out=[]
  while link in parents:
   j=parents[link];axis=j.find('axis');lim=j.find('limit');m=j.find('mimic');out.append(dict(name=j.attrib['name'],type=j.attrib['type'],T=transform(j).tolist(),axis=np.fromstring(axis.attrib['xyz'],sep=' ').tolist() if axis is not None else None,limits=[float(lim.attrib['lower']),float(lim.attrib['upper'])] if lim is not None else None,mimic=m.attrib if m is not None else None));link=j.find('parent').attrib['link']
  return out[::-1]
 out=dict(urdf_sha256=hashlib.sha256(a.urdf.read_bytes()).hexdigest(),source='User-delivered AR5/B06 URDF; FK checked against canonical USD at native startup',arms={},hands={})
 for side in ['L','R']:
  out['arms'][side]=chain(f'{side}_B06_base_link');out['hands'][side]={}
  for name in links:
   if name.startswith(side+'_B06_'):
    ch=chain(name);first=next((i for i,j in enumerate(ch) if j['name'].startswith(side+'_B06_')),len(ch));out['hands'][side][name]=ch[first:]
 a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
