from pathlib import Path
import time,json,subprocess,os
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');source=r/'reports/torque-reference-carrier-v7-fullchain64';pid=json.loads((source/'launch.json').read_text())['pid']
while Path('/proc/'+str(pid)+'/stat').exists():
 try:
  if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(3)
report=json.loads((source/'result.json').read_text());assert report['object_write_attempts']==0
if report['successes']>=45:raise SystemExit('Fullchain already strong; review before further search')
o=r/'reports/torque-carrier-v7-lift-search-v2';o.mkdir(exist_ok=True);e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1');cmd=['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/search_torque_lift_from_carrier.py'),'--root',str(r/'torque'),'--output',str(o),'--predecessor-bank',str(r/'reports/torque-qualified-insert-v7-bank.pt'),'--initial-parameters',str(r/'reports/torque-qualified-lift-search-v1/best.pt'),'--cases','7','--candidates','48','--iterations','4','--headless','--device','cuda:0'];p=subprocess.Popen(cmd,env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':cmd}))
