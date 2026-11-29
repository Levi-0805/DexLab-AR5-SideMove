"""Read-only startup/qualification audit of this run's own checkpoints."""
import argparse
import json
from pathlib import Path
import torch

parser=argparse.ArgumentParser();parser.add_argument('log_dir',type=Path)
parser.add_argument('--checkpoint',default='latest.pt');args=parser.parse_args()
initial=torch.load(args.log_dir/'initial.pt',map_location='cpu',weights_only=False)
current=torch.load(args.log_dir/args.checkpoint,map_location='cpu',weights_only=False)
states=current['model']
finite=all(torch.isfinite(value).all().item() for value in states.values() if isinstance(value,torch.Tensor))
changed={key:float((value-initial['model'][key]).abs().max()) for key,value in states.items()
         if isinstance(value,torch.Tensor) and key.startswith(('actors.','critic.','log_std'))}
report=dict(update=current['update'],finite=finite,initial_update=initial['update'],
            initial_optimizer_states=len(initial['optimizer']['state']),
            current_optimizer_states=len(current['optimizer']['state']),
            parameter_max_changes=changed,
            optimizer_step_range=[min(float(x['step']) for x in current['optimizer']['state'].values()),
                                  max(float(x['step']) for x in current['optimizer']['state'].values())],
            actor0_changed=any(v>0 for k,v in changed.items() if k.startswith('actors.0.')),
            actor1_changed=any(v>0 for k,v in changed.items() if k.startswith('actors.1.')))
assert report['finite'] and report['initial_optimizer_states']==0 and report['actor0_changed'] and report['actor1_changed'],report
print(json.dumps(report,indent=2))
