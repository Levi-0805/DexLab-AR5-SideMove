"""Inspect only this repository's selected SmallBoxHolding run."""
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[1]
run=json.loads((root/'logs/SmallBoxHolding-current.json').read_text())
print('Unit:',run['unit'])
print('Run:',run['run'])
subprocess.run(['systemctl','--user','show',run['unit'],'--property=ActiveState,SubState,MainPID,MemoryCurrent'])
status=Path(run['log'])/'status.json'
if status.exists(): print(status.read_text())
else: print('Startup pending; inspect',str(Path(run['run'])/'console.log'))
