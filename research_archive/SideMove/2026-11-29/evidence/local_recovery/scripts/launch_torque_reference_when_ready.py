from pathlib import Path
import os,time,json,subprocess
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');search=r/'reports/torque-qualified-lift-search-v1';pid=398973
while Path('/proc/'+str(pid)+'/stat').exists():
 try:
  if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
  rows=json.loads((search/'results.json').read_text())
  if any(x['hold']>=3 for x in rows) or len(rows)>=4:(search/'STOP').touch()
 except (FileNotFoundError,json.JSONDecodeError):pass
 time.sleep(3)
import torch
b=torch.load(search/'best.pt',map_location='cpu',weights_only=False)
if b['result']['hold']<1:raise SystemExit('No qualified Lift/Hold reference. Not launching full-chain teacher.')
o=r/'reports/torque-reference-fullchain-v1';o.mkdir(exist_ok=True);e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
c=['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/validate_torque_reference.py'),'--root',str(r/'torque'),'--parameters',str(search/'best.pt'),'--opener',str(r/'reports/torque-insert-cem-v1/best.pt'),'--insert',str(r/'reports/torque-clearance-reorient-insert-cem-v5/best.pt'),'--output',str(o),'--num-envs','64','--headless','--device','cuda:0']
p=subprocess.Popen(c,env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':c}))
