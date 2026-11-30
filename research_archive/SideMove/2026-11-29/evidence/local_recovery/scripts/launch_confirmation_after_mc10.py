import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127')
while pathlib.Path('/proc/379564/cmdline').exists():
 try:
  if pathlib.Path('/proc/379564/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
a=r/'reports/identity-bc-mc-ppo-native-v2/model-10.pt';assert a.exists()
o=r/'reports/native-final-verification-v1';o.mkdir(exist_ok=True)
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/verify_native_candidate.py'),'--root',str(r/'Ultra'),'--policy',str(a),'--split',str(r/'artifacts/final-confirmation-split.json'),'--output',str(o),'--headless','--device','cuda:0'],env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
