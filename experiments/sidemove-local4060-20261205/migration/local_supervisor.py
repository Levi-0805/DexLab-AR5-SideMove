"""Continue the frozen GPU6 run on the local RTX4060 with its original gates."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--base',type=Path,required=True)
p.add_argument('--python',type=Path,required=True)
p.add_argument('--target',type=int,default=9000)
a=p.parse_args()
root=a.base/'Ultra';out=a.base/'outputs/robust-native-v4'
state=a.base/'migration/local-supervisor.json'
stop=[False]
signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def status(phase,**kw):
    write(state,dict(phase=phase,supervisor_pid=os.getpid(),gpu='RTX4060',
                    num_envs=4096,minibatch=8192,target=target,
                    time=datetime.datetime.now().astimezone().isoformat(),**kw))

env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONPATH']=str(root)+':'+env.get('PYTHONPATH','')
env['CUDA_VISIBLE_DEVICES']='0'
for directory in ['.config','.cache','.local']:(a.base/directory).mkdir(exist_ok=True)
user_config=a.base/'.config/train-user.json'
if not user_config.exists():user_config.write_text('{}')
kit=(f'--/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false '
     f'--/renderer/multiGpu/autoEnable=false --/physics/cudaDevice=0 '
     f'--/app/userConfigPath={user_config} --/app/cachePath={a.base}/.cache/train '
     f'--/app/dataPath={a.base}/.local/train')
target=a.target;failures=0
while not stop[0] and not (a.base/'STOP').exists():
    free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<6200:
        status('waiting_for_memory',free_mb=free,required_mb=6200);time.sleep(10);continue
    command=[str(a.python),str(root/'scripts/side_move/robust_v4/train.py'),
             '--parent','artifacts/robust_v4/parent-5073.pt',
             '--train-domains','artifacts/robust_v4/workspace-v1/train-v2',
             '--development-domains','artifacts/robust_v4/workspace-v1/development',
             '--output',str(out),'--num-envs','4096','--minibatch','8192',
             '--updates',str(target),'--eval-every','50',
             '--resume',str(out/'latest.pt'),'--headless','--device','cuda:0','--kit_args='+kit]
    with (out/'local-training.log').open('a')as log:
        child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    launched=time.time();status('training',pid=child.pid,command=command,started=launched)
    geometry=False;requested=False
    while child.poll() is None:
        current=read(out/'status.json');promotion=read(out/'promotion.json')
        if (promotion.get('iteration',0)>7407 and promotion.get('level')==current.get('level')
            and promotion.get('chain_rate',0)>.90 and not promotion.get('rolled_back')
            and promotion.get('blocked_next_level')):
            geometry=True
        if stop[0] or (a.base/'STOP').exists() or geometry:
            if not requested:
                child.send_signal(signal.SIGTERM);requested=True
                status('saving_before_geometry_review'if geometry else 'saving_before_stop',pid=child.pid)
        time.sleep(5)
    current=read(out/'status.json');code=child.returncode
    if stop[0] or (a.base/'STOP').exists():
        status('stopped',returncode=code,iteration=current.get('iteration'));break
    if geometry:
        status('geometry_review',iteration=current.get('iteration'),promotion=read(out/'promotion.json'),
               reason='Current domain exceeds 90%; repair insufficient next-domain physical coverage before spending more updates.')
        break
    if code:
        failures+=1;status('child_failed',returncode=code,failures=failures,iteration=current.get('iteration'))
        if failures>=3:break
        time.sleep(10);continue
    failures=0
    if current.get('iteration',0)<target:
        status('unexpected_early_exit',iteration=current.get('iteration'));break
    promotion=read(out/'promotion.json')
    if (promotion.get('level')==9 and promotion.get('chain_rate',0)>.90
        and promotion.get('old_drop',1)<=.05 and not promotion.get('rolled_back')):
        status('final_validation_required',iteration=current['iteration'],promotion=promotion);break
    target=max(target,current['iteration'])+1500
    status('budget_extended',iteration=current['iteration'])
