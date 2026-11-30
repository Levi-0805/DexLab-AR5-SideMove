import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127')
while pathlib.Path('/proc/377225/cmdline').exists():
 try:
  if pathlib.Path('/proc/377225/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
result=json.loads((r/'reports/identity-bc-ppo-native-v1/chain-10.json').read_text())
if result['success_rate']>=.80:raise SystemExit('PPO development gate passed; use confirmation instead of critic warmstart')
o=r/'reports/bc-native-mc-critic-v1';o.mkdir(exist_ok=True)
e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/warmstart_identity_critic.py'),'--root',str(r/'Ultra'),'--initializer',str(r/'reports/bc-native-realchain-v1/initialized.pt'),'--holding-bank',str(r/'reports/identity-bc-ppo-native-v1/qualified-holding-bank.pt'),'--output',str(o),'--headless','--device','cuda:0'],env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
