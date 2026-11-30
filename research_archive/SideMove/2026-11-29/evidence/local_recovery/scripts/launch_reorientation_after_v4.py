import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127')
while pathlib.Path('/proc/389526/cmdline').exists():
 try:
  if pathlib.Path('/proc/389526/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
o=r/'reports/torque-clearance-reorient-insert-cem-v5';o.mkdir(exist_ok=True)
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/search_torque_clearance_reorient.py'),'--root',str(r/'torque'),'--opener',str(r/'reports/torque-insert-cem-v1/best.pt'),'--opening-bank',str(r/'reports/torque-adaptive-box-insert-cem-v3/real-opening-bank.pt'),'--output',str(o),'--headless','--device','cuda:0'],env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
