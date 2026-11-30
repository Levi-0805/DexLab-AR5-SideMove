import subprocess,os,time,pathlib,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');pid=354073
while pathlib.Path(f'/proc/{pid}/cmdline').exists():
 try:
  if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
o=r/'reports/torque-joint-recovery-seed20261127'
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/train_joint_recovery.py'),'--root',str(r/'torque'),'--output',str(o),'--profile','torque','--num-envs','128','--minibatch','1024','--updates','250','--headless','--device','cuda:0'],env=e,stdout=open(r/'reports/torque-joint-recovery-seed20261127.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
