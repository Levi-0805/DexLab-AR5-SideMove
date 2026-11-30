from pathlib import Path
import time,subprocess,os,json
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');p=Path('/proc/395827/stat')
while p.exists():
 try:
  if p.read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
o=r/'reports/torque-qualified-lift-search-v1';o.mkdir(exist_ok=True);e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
c=['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/search_lift_from_qualified_bank.py'),'--root',str(r/'torque'),'--output',str(o),'--predecessor-bank',str(r/'reports/torque-qualified-insert-v5-bank.pt'),'--profile','torque','--cases','5','--candidates','48','--iterations','12','--headless','--device','cuda:0']
p=subprocess.Popen(c,env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':c}))
