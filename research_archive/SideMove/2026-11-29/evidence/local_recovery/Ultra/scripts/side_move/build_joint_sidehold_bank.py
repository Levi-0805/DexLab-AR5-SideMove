"""Build holding resets from real current-policy Stage3 terminals, without edits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--bank',type=Path,default=Path('assets/reset_banks/SideMoveJointLHTB-v1.pt'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    old=torch.load(a.bank,map_location='cpu',weights_only=False)
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if cp['manifest']['recipe']!='sidemove-joint-lhtb-v1':raise ValueError('Expected original joint checkpoint')
    if cp['manifest']['bank_sha256']!=hashlib.sha256(a.bank.read_bytes()).hexdigest():raise ValueError('Parent seed bank differs')
    count=int(cp['bank']['policy_count'][3]);ring=cp['bank']['policy'][3,:count]
    if count<6656:raise ValueError('At least 6656 genuine online Stage3 terminals required')
    if len(torch.unique(ring,dim=0))!=len(ring):raise ValueError('Duplicate terminal states')
    order=torch.randperm(count,generator=torch.Generator().manual_seed(20261116))
    train_ix=order[:6144];held_ix=order[6144:6656]
    new={k:v.clone() if torch.is_tensor(v) else v for k,v in old.items()}
    new['recipe']='sidemove-joint-sidehold-v2'
    # All 8192 starts are measured successful Stage3 terminals: current policy
    # dominates; accepted original probe terminals retain historical coverage.
    new['seeds'][3]=torch.cat((ring[train_ix],old['seeds'][3,4096:6144]))
    new['groups'][3]=1
    new['holdout'][3]=ring[held_ix];new['holdout_groups'][3]=1
    target=new['seeds'][3,:6144,92:118]
    scale=torch.tensor(cp['manifest']['action_scale'])[3]
    distance=((target-target.median(0).values)/scale).square().mean(-1)
    selected=int(distance.argmin())
    new['holding_ready']=target[selected].tolist()
    new['holding_ready_source']=dict(seed_index=selected,online_ring_index=int(train_ix[selected]))
    new['stage4_diagnostic_starts']=old['holdout'][3].clone()
    new['stage4_diagnostic_groups']=old['holdout_groups'][3].clone()
    new['provenance']={**old['provenance'],
        'stage4_success':'Bilateral palm-or-thumb side support; original long-finger support; 3 s tolerant window',
        'parent_checkpoint_sha256':hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        'parent_iteration':cp['iteration'],'stage4_current_policy_terminals':6144,
        'stage4_original_probe_terminals':2048,'stage4_generated_holding_starts':0,
        'stage4_holdout_current_policy_terminals':512,'train_ring_indices':train_ix.tolist(),
        'holdout_ring_indices':held_ix.tolist(),
        'state_edits':'None: all q, qd, target, box/table states and DR copied byte-for-byte from successful Stage3 captures'}
    assert not set(train_ix.tolist())&set(held_ix.tolist())
    assert torch.equal(new['seeds'][3,:6144],ring[train_ix])
    assert torch.equal(new['holdout'][3],ring[held_ix])
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(new,a.output)
    receipt=dict(recipe=new['recipe'],validated=True,bank_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
        states_per_stage=8192,holdouts_per_stage=512,holding_ready=new['holding_ready'],
        holding_ready_source=new['holding_ready_source'],provenance=new['provenance'])
    a.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='provenance'}),flush=True)


if __name__=='__main__':main()
