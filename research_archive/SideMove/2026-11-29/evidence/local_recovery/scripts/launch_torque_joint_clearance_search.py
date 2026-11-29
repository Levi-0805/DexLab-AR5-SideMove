from pathlib import Path
import time,subprocess,json,os
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');pid=404798
while Path('/proc/'+str(pid)+'/stat').exists():
 try:
  if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(3)
report=json.loads((r/'reports/bc-torque-realchain-eval-v1/full-chain.json').read_text())
if report['successes']>=20:raise SystemExit('Existing pipeline may launch MC; do not compete for simulator GPU')
o=r/'reports/torque-joint-carrier-insert-cem-v7';o.mkdir(exist_ok=True);e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1');cmd=['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/search_torque_joint_carrier_insert.py'),'--root',str(r/'torque'),'--opener',str(r/'reports/torque-insert-cem-v1/best.pt'),'--opening-bank',str(r/'reports/torque-adaptive-box-insert-cem-v3/real-opening-bank.pt'),'--insertion-reference',str(r/'reports/torque-clearance-reorient-insert-cem-v5/best.pt'),'--carrier-reference',str(r/'reports/torque-right-carrier-cem-v6/best.pt'),'--output',str(o),'--iterations','4','--headless','--device','cuda:0'];p=subprocess.Popen(cmd,env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':cmd}))
