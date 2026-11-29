"""Apply latest DexGym wrist convex pieces to the fitted SideMove articulation.

Keep hand, flange, mass, joint and mimic definitions unchanged. A single convex
hull fills each wrist fork's gap; the upstream 10/5-piece decomposition retains
that gap. Only arm links 5 and 7 receive the upstream collision replacement.
"""
import argparse,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--lab-root',type=Path,default=ROOT/'.migration-cache/dexgym-lab')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import os,xml.etree.ElementTree as ET
 import numpy as np
 import trimesh
 from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Vt
 sys.path.insert(0,str(a.lab_root))
 from dexgym.reaching.geometry import collision_hulls
 from dexgym.reaching.workspace import transform
 source=a.lab_root/'assets/robot/usd/lab/robot.usd'
 output=source.with_name('robot_native_compact.usdc')
 original=Usd.Stage.Open(str(source));name=original.GetDefaultPrim().GetName()
 stage=Usd.Stage.CreateNew(str(output))
 root=UsdGeom.Xform.Define(stage,'/'+name).GetPrim();root.GetReferences().AddReference(source.name)
 stage.SetDefaultPrim(root);UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
 tree=ET.parse(a.lab_root/'assets/robot/lab/robot.urdf');counts={}
 for side in 'LR':
  for index in (5,7):
   body=f'{side}_arm_link{index}';prim=stage.GetPrimAtPath(f'/{name}/{body}');assert prim
   old=stage.GetPrimAtPath(f'/{name}/{body}/collisions');assert old
   old.SetActive(False);count=0
   for collision in tree.find(f"link[@name='{body}']").findall('collision'):
    element=collision.find('geometry/mesh')
    mesh=trimesh.load(a.lab_root/'assets/robot/lab'/element.get('filename'),force='mesh')
    mesh.apply_scale(np.fromstring(element.get('scale','1 1 1'),sep=' '))
    mesh.apply_transform(transform(collision.find('origin')))
    for hull in collision_hulls(body,mesh):
     collider=UsdGeom.Mesh.Define(stage,f'/{name}/{body}/native_collision/piece_{count}')
     collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(hull.vertices,dtype=np.float32)))
     collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(hull.faces),3,dtype=np.int32)))
     collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(hull.faces,dtype=np.int32).ravel()))
     collider.CreateSubdivisionSchemeAttr('none');collider.CreatePurposeAttr('guide')
     q=collider.GetPrim();UsdPhysics.CollisionAPI.Apply(q);UsdPhysics.MeshCollisionAPI.Apply(q).CreateApproximationAttr('convexHull')
     api=PhysxSchema.PhysxCollisionAPI.Apply(q);api.CreateContactOffsetAttr(.0003);api.CreateRestOffsetAttr(0.)
     count+=1
   assert count=={5:10,7:5}[index];counts[body]=count
 stage.GetRootLayer().Save()
 output.with_suffix('.json').write_text(json.dumps(dict(source=str(source),output=str(output),counts=counts,
  dexgym_commit='d543ab109c5e45ee2f203e8b01a978edd547cbcc',hand_colliders_changed=False),indent=2)+'\n')
 print('NATIVE_COLLISIONS',json.dumps(counts),flush=True)
except BaseException:
 import traceback,os
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
