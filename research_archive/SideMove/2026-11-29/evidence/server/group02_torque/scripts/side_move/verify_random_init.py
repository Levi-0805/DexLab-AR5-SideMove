"""Verify a real U0 checkpoint against eight freshly seeded neural networks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ar5.tasks.side_move.joint.ppo import IndependentBundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    m=saved['manifest'];seed=m['seed'] if 'seed' in m else m['config']['seed']
    assert saved['iteration']==0 and saved['samples']==0,'Not an initialization checkpoint'
    assert not m['pretrained_weights_loaded'] and not m.get('migration'),'Transferred policy weights detected'
    assert not m['imitation'],'Imitation initialization detected'
    ready=torch.tensor(m['ready']);scale=torch.tensor(m['action_scale'])
    std=torch.stack([saved['model'][f'policies.{k}.initial_std'] for k in range(4)])
    reference=IndependentBundle(m['observation_dim'],ready,scale,std,seed)
    results=[]
    for k,policy in enumerate(reference.policies):
        for family in ('actor','critic'):
            expected=getattr(policy,family).state_dict()
            actual={name:saved['model'][f'policies.{k}.{family}.{name}'] for name in expected}
            checked=0
            for name,value in expected.items():
                if family=='actor' and name=='6.bias':
                    # This is the declared physical ready-pose bias, computed
                    # by CPU here and by CUDA in the simulator initialization.
                    torch.testing.assert_close(actual[name],value,rtol=0,atol=2e-6)
                else:
                    torch.testing.assert_close(actual[name],value,rtol=0,atol=0)
                    checked+=value.numel()
            results.append(dict(stage=k+1,network=family,seed=seed+k,
                exact_seeded_parameters=checked,
                sha256=hashlib.sha256(b''.join(actual[n].numpy().tobytes() for n in sorted(actual))).hexdigest()))
    for key in ('actor_optimizers','critic_optimizers'):
        assert len(saved['ppo'][key])==4
        assert all(not v['state'] for v in saved['ppo'][key]),'Nonempty optimizer history'
    for key in ('samples','actor_steps','critic_steps'):
        assert (saved['ppo'][key]==0).all(),'Prior optimization counters detected'
    for key in ('policy_count','policy_total','mix_fraction','stage_episodes','stage_wins','group_episodes','group_wins'):
        assert (saved['bank'][key]==0).all(),'Inherited online bank or outcome history'
    receipt=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        iteration=0,samples=0,all_eight_networks_match_seed=True,empty_adam_optimizers=8,
        empty_online_reservoirs=True,empty_success_history=True,pretrained_weights_loaded=False,
        imitation=False,networks=results,
        physical_priors='Validated simulator reset bank, calibrated Gaussian deviations and declared physical ready-pose output biases remain in use; these are not trained network weights.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
