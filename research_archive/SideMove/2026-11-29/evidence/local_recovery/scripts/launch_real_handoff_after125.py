import subprocess,os,time,pathlib,json,signal,shutil
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');source=r/'reports/ppo-bilateral-seed20261127/model-125.pt';pid=346852
while not source.exists():time.sleep(2)
try:
 c=pathlib.Path(f'/proc/{pid}/cmdline').read_bytes();assert b'train_lift_recovery.py' in c and b'ppo-bilateral-seed20261127' in c
 os.kill(pid,signal.SIGTERM)
except FileNotFoundError:pass
while pathlib.Path(f'/proc/{pid}/cmdline').exists():
 try:
  if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(1)
o=r/'reports/ppo-real-handoff-seed20261127';shutil.copy2(source,o/'parent.pt')
(o/'reallocation.json').write_text(json.dumps({'old_pid':pid,'source':str(source),'reason':'Independent skills improved but original no-reset full chain at update100 still had zero Lift completions; replay actual predecessor endpoints.'}))
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/train_lift_recovery.py'),'--root',str(r/'Ultra'),'--output',str(o),'--resume',str(o/'parent.pt'),'--handoff-mix','0.5','--contact-noise','0.3','--dwell-potential','2.0','--num-envs','256','--updates','350','--headless','--device','cuda:0'],env=e,stdout=open(r/'reports/ppo-real-handoff-seed20261127.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
