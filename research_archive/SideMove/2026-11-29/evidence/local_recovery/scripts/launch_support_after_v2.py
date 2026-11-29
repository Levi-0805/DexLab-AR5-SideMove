import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127')
for pid in [363924,363925]:
 while pathlib.Path(f'/proc/{pid}/cmdline').exists():
  try:
   if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
  except FileNotFoundError:break
  time.sleep(2)
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
o=r/'reports/incremental-support-Ultra-seed20261127'
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/train_incremental_recovery.py'),'--root',str(r/'Ultra'),'--output',str(o),'--profile','Ultra','--num-envs','2048','--updates','300','--support-tcp',str(r/'artifacts/Ultra-support-tcp.json'),'--initial-eval','--headless','--device','cuda:0'],env=e,stdout=open(r/'reports/incremental-support-Ultra-seed20261127.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
