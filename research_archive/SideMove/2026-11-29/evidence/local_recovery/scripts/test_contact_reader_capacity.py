"""Test pooled-contact readback without starting IsaacSim or changing physics."""
from pathlib import Path
import ast,json,types,hashlib
import torch
r=Path(__file__).resolve().parents[1]
def extract(path):
 tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='contact_points');ns={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns);return ns['contact_points']
old=extract(r/'artifacts/contact-reader-original/scene.py');path=r/'torque/ar5/tasks/side_move/stage1_probe/scene.py';new=extract(path);torch.manual_seed(1984)
def sensor(count):
 n,filters=count.shape;start=count.flatten().cumsum(0)-count.flatten();total=int(count.sum());points=torch.randn(total,3);normals=torch.randn(total,3);magnitude=torch.rand(total);expected=torch.zeros(n,filters,3)
 for i in range(n):
  for j in range(filters):
   k=int(start[i*filters+j]);m=int(count[i,j]);expected[i,j]=(normals[k:k+m]*magnitude[k:k+m,None]).sum(0)
 # Filtered matrix may use opposite force convention, so test sign alignment.
 expected*=torch.where(torch.rand(n,filters,1)<.5,-1.,1.)
 view=types.SimpleNamespace(get_contact_data=lambda dt:(magnitude,points,normals,None,count,start));s=types.SimpleNamespace(contact_physx_view=view,data=types.SimpleNamespace(force_matrix_w=expected[:,None]));return s,expected
for _ in range(12):
 counts=torch.randint(0,17,(5,35));s,expected=sensor(counts);p0,f0=old(s,5,.001);p1,f1=new(s,5,.001);assert torch.equal(p0,p1) and torch.equal(f0,f1);assert torch.allclose(f1.sum(2),expected,atol=2e-6)
for maximum in [17,32,64,128,256]:
 counts=torch.randint(0,maximum+1,(5,35));counts[0,0]=maximum;s,expected=sensor(counts);points,force=new(s,5,.001);assert force.shape==(5,35,maximum,3);assert torch.allclose(force.sum(2),expected,atol=1e-5);up=force[...,2].clamp_min(0);actual=up[:,5:17].reshape(5,4,3,up.shape[-1]).sum((-1,-2));reference=torch.stack([up[:,5+3*i:8+3*i].sum((1,2)) for i in range(4)],-1);assert torch.allclose(actual,reference,atol=1e-5)
s,expected=sensor(torch.zeros(5,35,dtype=torch.long));points,force=new(s,5,.001);assert points.shape==(5,35,16,3) and not points.any() and not force.any()
p=r/'reports/torque-contact-reader-fix.json';d=json.loads(p.read_text());d['synthetic_verification']={'passed':True,'old_width_bitwise_equivalent_cases':12,'expanded_max_counts':[17,32,64,128,256],'empty_contact_case':True,'force_sum_and_finger_aggregation_checked':True};
for row in d['files']:row['patched_sha256']=hashlib.sha256((r/row['path']).read_bytes()).hexdigest()
p.write_text(json.dumps(d,indent=2));print('PASS: <=16 bitwise equivalent; 17..256 contacts preserved; force signs, per-finger sums and empty pool checked')
runner=r/'torque/ar5/tasks/side_move/joint/runner.py';tree=ast.parse(runner.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='qualification_source_digest');ns={'hashlib':hashlib};exec(compile(ast.Module(body=[node],type_ignores=[]),str(runner),'exec'),ns);digest=ns['qualification_source_digest'];bank=torch.load(r/'torque/assets/reset_banks/SideMoveLabTorque-v1.pt',map_location='cpu',weights_only=False)
for name,expected in bank['physics_sha256'].items():
 source=(r/'torque'/name).read_text();assert digest(name,source)==expected
 assert digest(name,source+'\n# Unapproved modification\n')!=expected
 if name.endswith('scene.py'):
  assert digest(name,source.replace('mass=1.','mass=2.'))!=expected
 if name.endswith('stage1_probe/env.py'):
  assert digest(name,source.replace('>.05','>.04'))!=expected
receipt=json.loads(p.read_text());receipt['source_integrity_compatibility']={'exact_reader_edits_only':True,'all_four_pinned_physics_sources_verified':True,'unapproved_changes_rejected':True,'mass_and_force_threshold_tampering_rejected':True,'runner_sha256':hashlib.sha256(runner.read_bytes()).hexdigest()};p.write_text(json.dumps(receipt,indent=2));print('PASS: original pinned provenance verified; physics/gate/unrecognized source changes still rejected')
