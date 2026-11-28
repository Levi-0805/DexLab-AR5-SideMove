"""Supervise only this V4 child; preserve other GPU jobs and original experiments."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--environment',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--gpu',type=int,default=6)
p.add_argument('--target',type=int,default=6000)
p.add_argument('--domains',type=Path,default=Path('artifacts/robust_v4'))
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--minibatch',type=int,default=4096)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
stop=[False]
signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))

def write(name,data):
    tmp=a.output/(name+'.tmp')
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(a.output/name)


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def launch(script,args,label):
    env=json.loads(a.environment.read_text())
    env['PYTHONPATH']=str(a.root)+':'+env.get('PYTHONPATH','')
    work=a.root.parent
    config=work/'.config'/f'{label}-user.config.json'
    config.parent.mkdir(exist_ok=True)
    if not config.exists():config.write_text('{}')
    kit=(f'--/persistent/isaac/asset_root/cloud=/home/shizhanxu/DexLab-SideMove-Ultra-nativepd-20261126/.sim-assets '
         f'--/renderer/activeGpu={a.gpu} --/renderer/multiGpu/enabled=false '
         '--/renderer/multiGpu/autoEnable=false --/physics/cudaDevice=0 '
         f'--/app/userConfigPath={config} --/app/cachePath={work}/.cache/{label} '
         f'--/app/dataPath={work}/.local/{label}-data')
    cmd=[str(a.root/'.runtime/bin/python'),str(a.root/'scripts/side_move/robust_v4'/script),*args,'--headless','--kit_args='+kit]
    with (a.output/f'{label}.log').open('a')as log:
        child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=Path(f'/proc/{child.pid}/stat').read_text().split()[21]
    write('supervisor.json',dict(phase=label,pid=child.pid,supervisor_pid=os.getpid(),command=cmd,
                                 gpu=a.gpu,num_envs=a.num_envs,target=a.target,started=time.time()))
    while child.poll() is None:
        if stop[0] or (a.output/'STOP').exists():
            path=Path(f'/proc/{child.pid}')
            if path.exists() and (path/'stat').read_text().split()[21]==identity:
                child.send_signal(signal.SIGTERM)
            stop[0]=True
        time.sleep(5)
    return child.returncode

failures=0
while not stop[0] and not (a.output/'STOP').exists():
    status=read(a.output/'status.json')
    iteration=status.get('iteration',0)
    smoke_complete=(a.output/'integration-passed.json').exists()
    if smoke_complete and iteration>=a.target:break
    free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<4500:
        write('supervisor.json',dict(phase='waiting_for_gpu_memory',free_mb=free,required_mb=4500,iteration=iteration,target=a.target,supervisor_pid=os.getpid()))
        time.sleep(15);continue
    target=a.target if smoke_complete else 2
    every=100 if smoke_complete else 2
    args=['--parent','artifacts/robust_v4/parent-5073.pt','--train-domains',str(a.domains/'train-v2'),
          '--development-domains',str(a.domains/'development'),'--output',str(a.output),
          '--num-envs',str(a.num_envs),'--minibatch',str(a.minibatch),'--updates',str(target),'--eval-every',str(every)]
    latest=a.output/'latest.pt'
    if latest.exists():args+=['--resume',str(latest)]
    code=launch('train.py',args,'train'if smoke_complete else 'integration')
    if stop[0] or (a.output/'STOP').exists():break
    status=read(a.output/'status.json')
    if code or not status:
        failures+=1
        write('last-child-failure.json',dict(returncode=code,attempt=failures,time=time.time()))
        if failures>=3:raise SystemExit('Three V4 child failures; inspect error.txt before restarting')
        time.sleep(15);continue
    failures=0
    if not smoke_complete:
        assert status['iteration']>=2 and set(status['stats'])=={'0','1','2','3'}
        reports=[read(a.output/'chain-2.json')]
        assert all(r and r['object_write_attempts']==0 and r['training_state_restore_max_error']<=5e-5 for r in reports)
        write('integration-passed.json',dict(iteration=status['iteration'],all_four_ppo_stages=True,
                                            continuous_home_to_chain=True,object_write_attempts=0,
                                            state_restore_errors=[r['training_state_restore_max_error']for r in reports]))

if not stop[0] and not (a.output/'STOP').exists():
    # Frozen final tests are read only after the training target is reached.
    test=a.root/a.domains/'test/starts.pt'
    if test.exists():
        levels=[k for k in read(test.parent/'coverage.json')['counts'] if k!='0']
        for label,extra in [('final-test',[]),('final-test-stochastic',['--stochastic'])]:
            code=launch('evaluate.py',['--checkpoint',str(a.output/'latest.pt'),'--domains',str(a.domains/'test'),
                        '--output',str(a.output/label),'--num-envs','256','--levels',*levels,'--final-test',*extra],label)
            if code:raise SystemExit(f'{label} failed: {code}')
        write('completed.json',dict(iteration=read(a.output/'status.json').get('iteration'),final_test=True,
                                    checkpoint_sha256=hashlib.sha256((a.output/'latest.pt').read_bytes()).hexdigest()))
    else:
        write('completed.json',dict(iteration=read(a.output/'status.json').get('iteration'),final_test=False,
                                    reason='Reserved test bank not present; evaluation still required'))
else:
    write('supervisor.json',dict(phase='stopped_by_request',supervisor_pid=os.getpid()))
