"""Share a memory-capable GPU; manage this child only, never other jobs."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--environment',type=Path,required=True)
p.add_argument('--gpu',type=int,default=2)
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--target',type=int,default=1500)
a=p.parse_args();out=a.root.parent/'outputs/fourfinger-slow';out.mkdir(parents=True,exist_ok=True)
stop=[False]
signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
def write(name,obj):
    temp=out/(name+'.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(out/name)
def read(name):
    try:return json.loads((out/name).read_text())
    except (OSError,ValueError):return {}
failures=0
while not stop[0] and not (out/'STOP').exists():
    status=read('status.json')
    if (out/'finished.json').exists() and read('finished.json').get('iteration',0)>=a.target:break
    free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<5000:
        write('supervisor.json',dict(phase='waiting_for_memory',gpu=a.gpu,free_mb=free,required_mb=5000,supervisor_pid=os.getpid()))
        time.sleep(10);continue
    uuid=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    env=json.loads(a.environment.read_text());env['CUDA_VISIBLE_DEVICES']=uuid
    env['CUDA_DEVICE_ORDER']='PCI_BUS_ID';env['PYTHONUNBUFFERED']='1'
    env['PYTHONPATH']=str(a.root)+':'+env.get('PYTHONPATH','')
    work=a.root.parent;config=work/'.config/user.config.json';config.parent.mkdir(exist_ok=True)
    if not config.exists():config.write_text('{}')
    kit=(f'--/persistent/isaac/asset_root/cloud=/home/shizhanxu/DexLab-SideMove-Ultra-nativepd-20261126/.sim-assets '
         f'--/renderer/activeGpu={a.gpu} --/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false '
         f'--/physics/cudaDevice=0 --/app/userConfigPath={config} --/app/cachePath={work}/.cache '
         f'--/app/dataPath={work}/.local')
    cmd=[str(a.root/'.runtime/bin/python'),str(a.root/'scripts/side_move/train_fourfinger_slow.py'),
         '--output',str(out),'--num-envs',str(a.num_envs),'--updates',str(a.target),'--headless','--device','cuda:0','--kit_args='+kit]
    if (out/'latest.pt').exists():cmd+=['--resume',str(out/'latest.pt')]
    with (out/'train.log').open('a') as log:
        child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write('supervisor.json',dict(phase='training',pid=child.pid,supervisor_pid=os.getpid(),gpu=a.gpu,gpu_uuid=uuid,
          target=a.target,num_envs=a.num_envs,started=time.time(),command=cmd,shared_gpu=True))
    while child.poll() is None:
        if stop[0] or (out/'STOP').exists():
            child.send_signal(signal.SIGTERM);stop[0]=True
        time.sleep(5)
    if stop[0]:break
    if child.returncode:
        failures+=1;write('last-failure.json',dict(returncode=child.returncode,failures=failures,time=time.time()))
        if failures>=3:raise SystemExit('Three own-child failures; inspect train.log')
        time.sleep(10)
    else:failures=0
write('supervisor-final.json',dict(stopped=stop[0],finished=read('finished.json'),time=time.time()))
