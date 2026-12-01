"""Run whole-hand warmup, then gated merged PPO on one memory-capable GPU."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--environment',type=Path,required=True)
p.add_argument('--gpu',type=int,default=1);p.add_argument('--num-envs',type=int,default=512);p.add_argument('--target',type=int,default=1500)
a=p.parse_args();work=a.root.parent;out=work/'outputs';out.mkdir(parents=True,exist_ok=True)
stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def write(name,x):
 p=out/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def run(script,args,label):
 while not stop[0]:
  free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  if free>=5500:break
  write('pipeline.json',dict(phase='waiting_for_memory',next=label,gpu=a.gpu,free_mb=free,supervisor_pid=os.getpid()));time.sleep(10)
 if stop[0]:return -15
 env=json.loads(a.environment.read_text());env['CUDA_VISIBLE_DEVICES']=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 env['PYTHONUNBUFFERED']='1';env['PYTHONPATH']=str(a.root)+':'+env.get('PYTHONPATH','')
 cfg=work/'.config'/f'{label}.json';cfg.parent.mkdir(exist_ok=True)
 if not cfg.exists():cfg.write_text('{}')
 kit=(f'--/persistent/isaac/asset_root/cloud=/home/shizhanxu/DexLab-SideMove-Ultra-nativepd-20261126/.sim-assets '
      f'--/renderer/activeGpu={a.gpu} --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false '
      f'--/physics/cudaDevice=0 --/app/userConfigPath={cfg} --/app/cachePath={work}/.cache/{label} --/app/dataPath={work}/.local/{label}')
 cmd=[str(a.root/'.runtime/bin/python'),str(a.root/'scripts/side_move'/script),*args,'--num-envs',str(a.num_envs),'--headless','--device','cuda:0','--kit_args='+kit]
 with (out/f'{label}.log').open('a')as log:child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 write('pipeline.json',dict(phase=label,gpu=a.gpu,pid=child.pid,supervisor_pid=os.getpid(),target=a.target,num_envs=a.num_envs,command=cmd,started=time.time()))
 while child.poll() is None:
  if stop[0] or (out/'STOP').exists():child.send_signal(signal.SIGTERM);stop[0]=True
  time.sleep(5)
 return child.returncode
warm=out/'warmup';merged=out/'merged';gate=warm/'hand-ready.json'
if not gate.exists():
 for attempt in range(3):
  args=['--transfer','artifacts/wholehand_20261201/gpu2-u1500.pt','--output',str(warm),'--updates',str(a.target),'--eval-every','50']
  if (warm/'latest.pt').exists():args+=['--resume',str(warm/'latest.pt')]
  rc=run('train_wholehand_warmup.py',args,'wholehand-warmup')
  if stop[0]:raise SystemExit(0)
  if rc==0:break
  write('last-failure.json',dict(phase='warmup',attempt=attempt+1,returncode=rc))
  if attempt==2:raise SystemExit('Three warmup failures; inspect logs')
if not gate.exists():
 write('pipeline.json',dict(phase='hand_gate_not_passed',merged_started=False,warmup=read(warm/'status.json'),next_action='Review whole-hand failures before extending or changing parameters; do not bypass the hand stability gate'))
 raise SystemExit(0)
# Verify the gate again before every launch. Trainer also checks checkpoint hash.
g=read(gate)
assert all(g[k]['lift_hold']/g[k]['candidates']>.90 and g[k]['task_speed_max_m_s']<.12 and g[k]['settling_failures']==0 for k in ['deterministic','stochastic'])
for target,label in [(2,'merged-integration'),(a.target,'merged-training')]:
 if read(merged/'status.json').get('iteration',0)>=target:continue
 for attempt in range(3):
  args=['--parent','artifacts/wholehand_20261201/gpu6-u5800.pt','--hand-checkpoint',str(warm/'latest.pt'),'--hand-gate',str(gate),'--output',str(merged),'--updates',str(target)]
  if (merged/'latest.pt').exists():args+=['--resume',str(merged/'latest.pt')]
  rc=run('train_wholehand_merged.py',args,label)
  if stop[0]:raise SystemExit(0)
  if rc==0:break
  write('last-failure.json',dict(phase=label,attempt=attempt+1,returncode=rc))
  if attempt==2:raise SystemExit('Three merged failures; inspect logs')
 s=read(merged/'status.json');assert s['iteration']>=target and set(s['stats'])=={'0','1','2','3'}
 if target==2:write('integration-passed.json',dict(actual_four_stage_updates=2,object_write_attempts=s['object_write_attempts'],hand_gate=g))
write('pipeline.json',dict(phase='completed',warmup_gate=g,merged=read(merged/'finished.json')))
