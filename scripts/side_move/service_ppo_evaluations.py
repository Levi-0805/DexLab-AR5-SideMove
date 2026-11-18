"""Consume immutable 4070 PPO policy snapshots on a second GPU, in iteration order."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from run_world_model_cluster import Nodes, atomic


def run(args):
    nodes=Nodes(args)
    args.local.mkdir(parents=True,exist_ok=True)
    queue=args.remote/'evaluation-queue'
    while True:
        _, listing=nodes.command('remote',['ls','-1',str(queue)])
        steps=sorted(int(Path(name).stem.split('-')[1]) for name in listing.splitlines()
                     if name.startswith('policy-') and name.endswith('.pt'))
        for step in steps:
            out=args.local/f'U{step:05d}'
            out.mkdir(exist_ok=True)
            snapshot=out/'policy.pt'
            if not snapshot.exists():
                nodes.get(queue/f'policy-{step}.pt',snapshot)
            for kind,n in [('skills',2048),('chain',256),('noisy',4096)]:
                target=out/f'{kind}.json'
                if not target.exists():
                    with (out/f'{kind}.log').open('a') as log:
                        subprocess.run([str(args.python),str(Path(__file__).with_name('validate_ppo_snapshot.py')),
                            '--headless','--checkpoint',str(snapshot),'--output',str(target),'--kind',kind,
                            '--num-envs',str(n)],stdout=log,stderr=subprocess.STDOUT,check=True)
                if not (out/(kind+'.sent')).exists():
                    nodes.put(target,args.remote/'external-evaluations'/f'{kind}-{step}.json')
                    (out/(kind+'.sent')).touch()
            report=json.loads((out/'chain.json').read_text())
            if report['success_rate']>=.99:
                atomic(args.local/'first-chain-99.json',report)
                nodes.put(args.local/'first-chain-99.json',args.remote/'first-chain-99.json')
                if nodes.active('remote',args.unit):
                    nodes.command('remote',['systemctl','--user','kill','--kill-who=main','--signal=TERM',args.unit])
                return
        if nodes.read_json('remote',args.remote/'exit.json') is not None:
            # A final policy may have appeared after listing the queue.
            _,final=nodes.command('remote',['ls','-1',str(queue)])
            if final==listing: return
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('local','remote','python','server-config'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--unit',required=True)
    run(p.parse_args())
