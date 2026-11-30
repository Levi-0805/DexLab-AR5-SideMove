from pathlib import Path
import time,json,subprocess,os
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');first=r/'reports/torque-reference-fullchain-v1'
pid=json.loads((first/'launch.json').read_text())['pid']
while Path('/proc/'+str(pid)+'/stat').exists():
 try:
  if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(3)
report=json.loads((first/'result.json').read_text());assert report['object_write_attempts']==0
if report['successes']<8:raise SystemExit('Too few fullchain wins for broad collection; investigate first')
o=r/'reports/torque-reference-development256-v2';o.mkdir(exist_ok=True);e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
c=['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/validate_torque_reference_banks.py'),'--root',str(r/'torque'),'--parameters',str(r/'reports/torque-qualified-lift-search-v1/best.pt'),'--opener',str(r/'reports/torque-insert-cem-v1/best.pt'),'--insert',str(r/'reports/torque-clearance-reorient-insert-cem-v5/best.pt'),'--output',str(o),'--num-envs','256','--headless','--device','cuda:0']
p=subprocess.Popen(c,env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':c}))
