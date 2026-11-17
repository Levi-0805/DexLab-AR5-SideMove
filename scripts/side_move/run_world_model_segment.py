"""Supervise an unchanged native learner for one resumable GPU-allocation segment."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.config.is_file():raise FileNotFoundError(args.config)
    if args.checkpoint and not args.checkpoint.is_file():raise FileNotFoundError(args.checkpoint)
    env=os.environ.copy();env.update(OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y',ISAACSIM_ACCEPT_EULA='Y',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
    env['LD_LIBRARY_PATH']=str(args.python_env/'lib')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    command=[str(args.python_env/'bin/python'),str(args.source/'scripts/side_move/joint.py'),'train','--headless',
             '--config',str(args.config),'--num-envs','4096','--updates','30000','--output',str(args.output)]
    if args.checkpoint:command+=['--checkpoint',str(args.checkpoint)]
    began=time.monotonic();stopping=False;reason=None
    status_file=args.output/'status.json'
    previous_stamp=status_file.stat().st_mtime_ns if status_file.exists() else 0
    with (args.output/'train.log').open('a') as log:
        child=subprocess.Popen(command,cwd=args.source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        def stop(*unused):
            nonlocal stopping,reason
            stopping=True;reason='external_stop'
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        stop_at=None
        while child.poll() is None:
            status_file=args.output/'status.json'
            status=json.loads(status_file.read_text()) if status_file.exists() else None
            fresh_status=status_file.exists() and status_file.stat().st_mtime_ns>previous_stamp
            if not stopping and fresh_status and status and status['elapsed']>=args.target_elapsed:
                stopping=True;reason='allocation_segment_complete'
            if stopping and stop_at is None:
                os.killpg(child.pid,signal.SIGTERM);stop_at=time.monotonic()
            if stop_at and time.monotonic()-stop_at>900:
                os.killpg(child.pid,signal.SIGKILL);reason='graceful_stop_timeout';break
            atomic(args.output/'segment-status.json',dict(pid=child.pid,wall_seconds=time.monotonic()-began,
                target_elapsed=args.target_elapsed,learner_iteration=status.get('iteration') if status else None,
                learner_elapsed=status.get('elapsed') if status else None,stop_reason=reason,command=command))
            time.sleep(5)
        code=child.wait();exit_file=args.output/'exit.json'
        native=json.loads(exit_file.read_text()) if exit_file.exists() else None
        success=code==0 and native is not None and native['elapsed']>=args.target_elapsed
        atomic(args.output/'segment-exit.json',dict(exit_code=code,successful=success,stop_reason=reason,
            wall_seconds=time.monotonic()-began,target_elapsed=args.target_elapsed,learner_exit=native,command=command))
        if not success:raise RuntimeError('Learner ended before its allocation target; inspect train.log and segment-exit.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','python-env','config','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--target-elapsed',type=float,required=True)
    run(parser.parse_args())
