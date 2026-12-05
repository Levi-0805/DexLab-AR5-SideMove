"""Continue V4 budgets and avoid repeating a solved range behind a blocked frontier.

Only the V4 supervisor identified by its /proc command is signalled. This
process does not claim that a geometric blockage has been repaired.
"""
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def decide(status,promotion,supervisor):
    if supervisor.get('phase')!='train':return None
    if (promotion.get('level')==status.get('level') and promotion.get('chain_rate',0)>.90
        and not promotion.get('rolled_back') and promotion.get('blocked_next_level')):
        return 'geometry_review'
    # The final declared rectangle still needs its independent policy test.
    candidate=(promotion.get('iteration')==status.get('iteration') and promotion.get('level')==9 and promotion.get('chain_rate',0)>.90
               and promotion.get('old_drop',1)<=.05 and not promotion.get('rolled_back'))
    if status.get('iteration',0)>=supervisor.get('target',6000) and not candidate:
        return 'extend_budget'
    return None


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    state_path=a.output/'governor.json'
    if not state_path.exists():write(state_path,dict(phase='observing',pid=os.getpid(),goal_complete=False))
    while not stop[0] and not (a.root/'.ops/STOP_GOVERNOR').exists() and not (a.output/'STOP').exists():
        if (a.output/'completed.json').exists():break
        if read(state_path).get('phase')=='geometry_review':
            # A reviewed data/controller repair must clear this marker before
            # resuming. Do not burn GPU time on an already solved smaller range.
            time.sleep(10);continue
        status=read(a.output/'status.json');promotion=read(a.output/'promotion.json');sup=read(a.output/'supervisor.json')
        action=decide(status,promotion,sup)
        if not action:
            time.sleep(10);continue
        pid=sup['supervisor_pid'];proc=Path('/proc')/str(pid)
        try:
            command=(proc/'cmdline').read_bytes()
            assert str(a.root).encode() in command and b'robust_v4/server_supervisor.py' in command
            identity=(proc/'stat').read_text().split()[21]
        except (OSError,AssertionError):
            time.sleep(10);continue
        event=dict(phase='saving_before_'+action,action=action,iteration=status['iteration'],
                   level=status['level'],promotion=promotion,old_target=sup['target'],time=time.time())
        write(state_path,event)
        if (proc/'stat').read_text().split()[21]==identity:os.kill(pid,signal.SIGTERM)
        for _ in range(240):
            if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':break
            time.sleep(5)
        else:
            write(state_path,dict(event,phase='error',reason='Supervisor did not finish its checkpoint'));break
        exit_record=read(a.output/'exit.json')
        if exit_record.get('iteration',-1)<status['iteration'] or not exit_record.get('signal_requested'):
            write(state_path,dict(event,phase='error',reason='Clean checkpoint exit not confirmed'));break
        if action=='geometry_review':
            write(state_path,dict(event,phase=action,checkpoint_iteration=exit_record['iteration'],
                  reason='Current range exceeds 90%; next range has insufficient physical coverage. Repair geometry/approach before expanding.',
                  goal_complete=False))
            continue
        launch_path=a.root/'v4-launch.json';launch=read(launch_path);command=launch['command']
        latest=read(a.output/'promotion.json')
        candidate=(latest.get('iteration')==exit_record['iteration'] and latest.get('level')==9
                   and latest.get('chain_rate',0)>.90 and latest.get('old_drop',1)<=.05 and not latest.get('rolled_back'))
        new_target=exit_record['iteration'] if candidate else max(sup['target'],exit_record['iteration'])+1500
        command[command.index('--target')+1]=str(new_target)
        with (a.root/'supervisor.log').open('a')as log:
            child=subprocess.Popen(command,cwd=a.root/'Ultra',stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        launch.update(command=command,supervisor_pid=child.pid);write(launch_path,launch)
        write(state_path,dict(event,phase='final_test_ready' if candidate else 'training_extended',new_target=new_target,supervisor_pid=child.pid,
                             checkpoint_iteration=exit_record['iteration'],goal_complete=False))
