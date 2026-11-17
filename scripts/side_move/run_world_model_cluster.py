"""Rotate three ongoing WM configurations across the 4070 and local 5060.

One solo worker on 4070, two concurrent workers on 5060. Every three phases each
configuration has experienced both assignments equally. Source/learning config
stay fixed; checkpoints preserve optimizers and replay refills on normal resume.
The private server-config path is read only for SSH and is never archived.
"""
import argparse
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import time


ARMS=('private','shared','matched')


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


class Nodes:
    def __init__(self,args):self.args=args

    def connect(self):
        import paramiko
        lines=self.args.server_config.read_text().splitlines()
        row=next(line for line in lines if line.startswith('| 4070') and '`192.168.1.111:22`' in line)
        values=[x.strip().strip('`') for x in row.split('|')[1:-1]]
        client=paramiko.SSHClient();client.load_system_host_keys()
        client.connect('192.168.1.111',username=values[2],password=values[3],timeout=15,
                       allow_agent=False,look_for_keys=False)
        return client

    def command(self,node,command,check=True):
        if node=='local':
            result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            code,output=result.returncode,result.stdout
        else:
            with self.connect() as client:
                _,stdout,stderr=client.exec_command(shlex.join(command),timeout=60)
                output=stdout.read().decode()+stderr.read().decode();code=stdout.channel.recv_exit_status()
        if check and code:raise RuntimeError(f'{node}: {command[0]} failed: {output}')
        return code,output

    def read_json(self,node,path):
        if node=='local':return json.loads(Path(path).read_text()) if Path(path).exists() else None
        with self.connect() as client:
            with client.open_sftp() as sftp:
                try:
                    with sftp.open(str(path)) as stream:return json.loads(stream.read())
                except FileNotFoundError:return None

    def get(self,remote,local):
        local=Path(local);local.parent.mkdir(parents=True,exist_ok=True);tmp=local.with_suffix('.download')
        with self.connect() as client:
            with client.open_sftp() as sftp:sftp.get(str(remote),str(tmp))
        tmp.replace(local)

    def put(self,local,remote):
        self.command('remote',['mkdir','-p',str(Path(remote).parent)])
        temporary=str(remote)+'.upload'
        with self.connect() as client:
            with client.open_sftp() as sftp:
                sftp.put(str(local),temporary);sftp.posix_rename(temporary,str(remote))

    def root(self,node):return self.args.root if node=='local' else self.args.remote_root
    def source(self,node):return self.args.source if node=='local' else self.args.remote_source
    def python_env(self,node):return self.args.python_env if node=='local' else self.args.remote_python_env

    def active(self,node,unit):
        return self.command(node,['systemctl','--user','is-active','--quiet',unit],check=False)[0]==0


def launch(nodes,job):
    node,output,unit=job['node'],Path(job['output']),job['unit']
    if nodes.active(node,unit):return
    completed=nodes.read_json(node,output/'segment-exit.json')
    if completed and completed['successful']:return
    if completed:
        # Continue an interrupted segment from its own saved progress.
        native=nodes.read_json(node,output/'exit.json')
        if native:
            job['checkpoint']=str(output/'latest.pt')
            # A new transient unit must use the new checkpoint; restarting an
            # old unit would reuse its original ExecStart and discard progress.
            job['unit']=unit=unit+f'-resume-{int(time.time())}'
    code=nodes.command(node,['systemctl','--user','show',unit,'-p','LoadState','--value'],check=False)[1].strip()
    if code not in ('','not-found'):
        nodes.command(node,['systemctl','--user','reset-failed',unit],check=False)
        # Existing inactive units retain the same deterministic phase command.
        result=nodes.command(node,['systemctl','--user','restart',unit],check=False)
        if result[0]==0:return
    command=['systemd-run','--user','--unit='+unit,'--property=Restart=no','--property=TimeoutStopSec=1000',
        '/usr/bin/python3',str(nodes.source(node)/'scripts/side_move/run_world_model_segment.py'),
        '--source',str(nodes.source(node)),'--python-env',str(nodes.python_env(node)),
        '--config',job['config'],'--output',str(output),'--target-elapsed',str(job['target_elapsed'])]
    if job['checkpoint']:command+=['--checkpoint',job['checkpoint']]
    nodes.command(node,command)


def cold_validation(nodes,phase,state):
    root=nodes.args.remote_root/'common-validation'/f'cycle-{phase//3:02d}'
    reports={}
    for arm in ARMS:
        parent=Path(state['latest'][arm]['path'])
        remote=root/f'{arm}.pt';nodes.put(parent,remote)
        reports[arm]={}
        for kind,worlds in [('skills',2048),('chain',256)]:
            output=root/f'{arm}-{kind}'
            report=nodes.read_json('remote',output/'validation.json')
            if report is None:
                command=['env','LD_LIBRARY_PATH='+str(nodes.args.remote_python_env/'lib'),
                    'OMNI_KIT_ACCEPT_EULA=YES','ACCEPT_EULA=Y','ISAACSIM_ACCEPT_EULA=Y',
                    'OMP_NUM_THREADS=4','MKL_NUM_THREADS=4','CUDA_VISIBLE_DEVICES=0',
                    str(nodes.args.remote_python_env/'bin/python'),
                    str(nodes.args.remote_source/'scripts/side_move/validate_world_model_policy.py'),
                    '--headless','--source',str(nodes.args.remote_source),'--checkpoint',str(remote),
                    '--kind',kind,'--num-envs',str(worlds),'--output',str(output)]
                # Run the validation as a durable remote unit and poll, rather
                # than tying a long native rollout to an SSH channel timeout.
                unit=f'ar5-wmlong-val-{phase:02d}-{arm}-{kind}'
                if not nodes.active('remote',unit):
                    nodes.command('remote',['systemd-run','--user','--unit='+unit,'--property=Restart=no',
                        '--working-directory='+str(nodes.args.remote_source),*command])
                while nodes.active('remote',unit):time.sleep(20)
                report=nodes.read_json('remote',output/'validation.json')
                if report is None:raise RuntimeError(f'Common native validation failed: {arm} {kind}')
            reports[arm][kind]=report
            atomic(nodes.args.root/'common-validation'/f'cycle-{phase//3:02d}'/f'{arm}-{kind}.json',report)
    matched={kind:len({json.dumps(reports[a][kind]['initial_input_sha256'],sort_keys=True) for a in ARMS})==1 for kind in ('skills','chain')}
    if not all(matched.values()):raise RuntimeError('Common validation physical starts differ')
    result=dict(arms=reports,matched_physical_starts=matched)
    atomic(nodes.args.root/'common-validation'/f'cycle-{phase//3:02d}'/'summary.json',result)
    return all(row['chain']['success_rate']>=.99 for row in reports.values())


def run(args):
    nodes=Nodes(args);args.root.mkdir(parents=True,exist_ok=True)
    state_file=args.root/'controller-state.json'
    if state_file.exists():state=json.loads(state_file.read_text())
    else:
        state=dict(completed_phase=0,latest={})
        for arm in ARMS:
            receipt=json.loads((args.root/'seeds'/arm/'continuation.json').read_text())
            state['latest'][arm]=dict(node='remote' if arm=='private' else 'local',
                path=str((args.remote_root if arm=='private' else args.root)/'seeds'/arm/'seed.pt') if arm!='matched' else None,
                elapsed=receipt['elapsed'],iteration=receipt['iteration'],samples=receipt['samples'])
        atomic(state_file,state)
    for arm in ARMS:nodes.put(args.root/'seeds'/arm/'config.json',args.remote_root/'seeds'/arm/'config.json')
    if state['completed_phase'] and state['completed_phase']%3==0 and state['completed_phase'] not in state.get('validated_phases',[]):
        if cold_validation(nodes,state['completed_phase'],state):return
        state.setdefault('validated_phases',[]).append(state['completed_phase']);atomic(state_file,state)
    for phase in range(state['completed_phase']+1,args.phases+1):
        folder=args.root/f'phase-{phase:02d}';plan_file=folder/'allocation.json'
        if plan_file.exists():jobs=json.loads(plan_file.read_text())
        else:
            jobs=[];solo=ARMS[(phase-1)%3]
            for arm in ARMS:
                node='remote' if arm==solo else 'local';root=nodes.root(node)
                parent=state['latest'][arm];checkpoint=parent['path']
                if checkpoint and parent['node']!=node:
                    if parent['node']=='remote':
                        local=args.root/'checkpoints'/f'parent-{phase:02d}-{arm}.pt';nodes.get(checkpoint,local);checkpoint=str(local)
                    if node=='remote':
                        remote=args.remote_root/'incoming'/f'phase-{phase:02d}-{arm}.pt';nodes.put(checkpoint,remote);checkpoint=str(remote)
                output=root/f'phase-{phase:02d}'/arm;unit=f'ar5-wmlong-p{phase:02d}-{arm}'
                existing=nodes.read_json(node,output/'segment-status.json')
                goal=existing['target_elapsed'] if existing else parent['elapsed']+args.hours_per_phase*3600
                jobs.append(dict(arm=arm,node=node,unit=unit,checkpoint=checkpoint,
                    config=str(root/'seeds'/arm/'config.json'),output=str(output),target_elapsed=goal,
                    starting_state=parent,gpu='4070 Ti SUPER solo' if node=='remote' else '5060 Ti, two concurrent learners'))
            atomic(plan_file,jobs)
        for job in jobs:launch(nodes,job)
        atomic(plan_file,jobs)
        while True:
            complete=True;progress=[]
            for job in jobs:
                node,output=job['node'],Path(job['output']);active=nodes.active(node,job['unit'])
                status=nodes.read_json(node,output/'status.json')
                result=nodes.read_json(node,output/'segment-exit.json')
                progress.append(dict(arm=job['arm'],node=node,gpu=job['gpu'],active=active,status=status,segment=result))
                if active:complete=False
                elif result is None or not result['successful']:
                    atomic(args.root/'controller-error.json',dict(phase=phase,job=job,result=result))
                    raise RuntimeError(f"Segment failed: {job['arm']} on {node}; healthy workers remain checkpointed/supervised")
            atomic(args.root/'cluster-status.json',dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                phase=phase,max_phases=args.phases,hours_per_phase=args.hours_per_phase,workers=progress))
            if complete:break
            time.sleep(20)
        for job in jobs:
            arm,node,output=job['arm'],job['node'],Path(job['output'])
            result=nodes.read_json(node,output/'segment-exit.json');native=result['learner_exit']
            canonical=args.root/'checkpoints'/f'phase-{phase:02d}-{arm}.pt'
            if node=='remote':nodes.get(output/'latest.pt',canonical)
            else:canonical=output/'latest.pt'
            state['latest'][arm]=dict(node='local',path=str(canonical),elapsed=native['elapsed'],
                                     iteration=native['iteration'],samples=native['samples'])
            atomic(folder/arm/'segment-exit-copy.json',result)
        state['completed_phase']=phase;atomic(state_file,state)
        if phase%3==0:
            converged=cold_validation(nodes,phase,state)
            state.setdefault('validated_phases',[]).append(phase);atomic(state_file,state)
            if converged:
                atomic(args.root/'converged.json',dict(phase=phase,criterion='All three native chains >=99% in common cold validation',state=state));break
    atomic(args.root/'controller-exit.json',dict(completed_phase=state['completed_phase'],latest=state['latest']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','remote-root','source','remote-source','python-env','remote-python-env','server-config'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phases',type=int,default=12)
    parser.add_argument('--hours-per-phase',type=float,default=2.)
    run(parser.parse_args())
