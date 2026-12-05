"""Authorized bounded SideMove continuation; never edits original experiments."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PYTHON = '/home/aaa/miniconda3/envs/isaaclab50/bin/python'
OUT = ROOT/'outputs/robust-native-v4'
STATUS = ROOT/'pipeline-status.json'
STOP = False

def write(phase, **fields):
    result = dict(phase=phase, controller_pid=os.getpid(), time=datetime.datetime.now().astimezone().isoformat(),
                  authorized_target_iteration=9000, actual_training_started=False, **fields)
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(STATUS)

def on_stop(*_):
    global STOP
    STOP = True

def run_stage(name, command, timeout):
    env = os.environ.copy()
    env['PYTHONUNBUFFERED']='1'
    env['CUDA_VISIBLE_DEVICES']='0'
    env['PYTHONPATH']=str(ROOT/'Ultra')
    with (ROOT/(name+'.log')).open('a') as log:
        child = subprocess.Popen(command, cwd=ROOT/'Ultra', env=env, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    start = time.monotonic()
    write(name, child_pid=child.pid, command=command, training_child_launched=name=='training',
          note='A launched training process is not evidence of a completed PPO update.')
    while child.poll() is None:
        if STOP or (ROOT/'STOP').exists() or time.monotonic()-start > timeout:
            child.terminate()
            try: child.wait(timeout=120)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
            return False
        time.sleep(3)
    return child.returncode == 0

def main():
    lock=(ROOT/'pipeline.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,on_stop)
    signal.signal(signal.SIGINT,on_stop)
    start=time.monotonic()
    while not STOP and not (ROOT/'STOP').exists():
        probe=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                             capture_output=True,text=True,timeout=15)
        if probe.returncode:
            write('waiting_for_gpu_driver', gpu_error=probe.stderr.strip() or probe.stdout.strip(),
                  next_action='Record iteration 8300, then resume unchanged PPO to iteration 9000.',
                  waiting_deadline_hours=24)
        else:
            free=int(probe.stdout.splitlines()[0])
            if free>=6200:
                cuda=subprocess.run([PYTHON,'-c','import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'],
                                    capture_output=True,text=True,timeout=30)
                if cuda.returncode==0:break
                write('waiting_for_cuda', gpu_error=cuda.stderr[-1200:])
            else:write('waiting_for_gpu_memory', free_mb=free, required_mb=6200)
        if time.monotonic()-start>86400:
            write('blocked_gpu_after_24h');return
        time.sleep(30)
    if STOP or (ROOT/'STOP').exists():write('stopped_before_launch');return
    recording={}
    for stage in ['capture','render']:
        recording[stage]=run_stage(stage,[PYTHON,str(ROOT/'recording'/(stage+'.py'))],3600)
        if not recording[stage]:break
    (ROOT/'recording/result.json').write_text(json.dumps(recording,indent=2)+'\n')
    if STOP or (ROOT/'STOP').exists():write('stopped_after_recording',recording=recording);return
    command=[PYTHON,str(ROOT/'Ultra/scripts/side_move/robust_v4/train.py'),
             '--parent','artifacts/robust_v4/parent-5073.pt',
             '--train-domains','artifacts/robust_v4/workspace-v1/train-v2',
             '--development-domains','artifacts/robust_v4/workspace-v1/development',
             '--resume',str(OUT/'latest.pt'),'--output',str(OUT),
             '--num-envs','4096','--minibatch','8192','--updates','9000','--eval-every','50',
             '--headless','--device','cuda:0']
    ok=run_stage('training',command,86400)
    current=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
    updated=current.get('iteration',0)>8300
    write('training_budget_finished' if ok and current.get('iteration',0)>=9000 else 'training_needs_review',
          recording=recording, completed_ppo_update_observed=updated,
          last_completed_iteration=current.get('iteration'), return_success=ok)

if __name__=='__main__':
    try:main()
    except Exception as error:
        write('controller_error',error=type(error).__name__+': '+str(error))
        raise
