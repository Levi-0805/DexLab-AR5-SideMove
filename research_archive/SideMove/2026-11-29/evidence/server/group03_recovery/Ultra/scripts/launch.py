"""Freeze a reviewed clean source tree and start an owned local systemd learner."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--python',default=sys.executable)
parser.add_argument('--num-envs',type=int,default=1024)
parser.add_argument('--updates',type=int,default=3000)
args=parser.parse_args()
subprocess.run(['git','diff','--exit-code','HEAD'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
if free<6000: raise RuntimeError(f'Insufficient free GPU memory for the qualified learner: {free} MiB')
stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
run=Path.home()/'dexlab-ar5-experiments'/f'small-box-holding-{stamp}'
source=run/'source';source.mkdir(parents=True)
for item in ['ar5','scripts','configs','assets/AR5','pyproject.toml','LICENSE']:
    original=ROOT/item;destination=source/item
    destination.parent.mkdir(parents=True,exist_ok=True)
    if original.is_dir(): shutil.copytree(original,destination,ignore=shutil.ignore_patterns('__pycache__'))
    else: shutil.copy2(original,destination)
unit=f'dexlab-ar5-smallboxholding-{stamp}'
log=run/'training';log.mkdir()
command=[args.python,str(source/'scripts/train.py'),'--task','SmallBoxHolding','--headless',
         '--num-envs',str(args.num_envs),'--updates',str(args.updates),'--horizon','120',
         '--minibatch','8192','--epochs','5','--eval-every','25','--log-dir',str(log)]
files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
record=dict(source_commit=sha,run=str(run),source=str(source),log=str(log),unit=unit+'.service',command=command,
            source_sha256=files,initial_free_gpu_mib=free,created_at=datetime.datetime.now().isoformat())
(run/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
subprocess.run(['systemd-run','--user','--unit',unit,'--property=Restart=no',
    '--property=MemoryMax=18G','--property=MemoryHigh=16G','--property=OOMPolicy=stop',
    '--property=TimeoutStopSec=90','--property=KillSignal=SIGTERM',
    f'--property=WorkingDirectory={source}',f'--property=StandardOutput=append:{run}/console.log',
    f'--property=StandardError=append:{run}/console.log','--setenv=CUDA_VISIBLE_DEVICES=0',
    '--setenv=PYTHONUNBUFFERED=1','--setenv=OMP_NUM_THREADS=6',*command],check=True)
(ROOT/'logs').mkdir(exist_ok=True)
(ROOT/'logs/SmallBoxHolding-current.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record|{'source_sha256':'recorded in launch.json'},indent=2))
