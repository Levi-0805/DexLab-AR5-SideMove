import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127')
while pathlib.Path('/proc/373041/cmdline').exists():
 try:
  if pathlib.Path('/proc/373041/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
assert (r/'reports/cem-physical-grasp-v1/results.json').exists()
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
o=r/'reports/cem-reference-chain-v1';o.mkdir(exist_ok=True)
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/validate_trajectory_reference.py'),'--root',str(r/'Ultra'),'--parameters',str(r/'reports/cem-physical-grasp-v1/best.pt'),'--output',str(o),'--headless','--device','cuda:0'],env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
