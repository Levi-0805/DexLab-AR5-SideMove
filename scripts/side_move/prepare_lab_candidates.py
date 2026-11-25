"""Retarget disjoint old-bank pose proposals; outputs are NOT validated reset banks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ar5.lab_model import arm, ACTIVE, ARM_NAMES, contract
from retarget_lab_ready import legacy_arm, solve_pose


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=1024)
    p.add_argument('--holdout', type=int, default=256)
    p.add_argument('--holding-multiplier',type=int,default=1,help='More independent Stage4 proposals before physical filtering')
    p.add_argument('--holding-height-offset',type=float,default=0.,help='Translate the initial Stage4 grasp upward before native qualification')
    p.add_argument('--holding-squeeze-offset',type=float,default=0.,help='Initial inward palm translation per side for Stage4 proposals')
    p.add_argument('--holding-left-squeeze',type=float,help='Override left inward palm translation')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(20261125)
    source=ROOT/'assets/reset_banks/SideMoveJointSideHold-v2.pt'
    old=torch.load(source,map_location='cpu',weights_only=False)
    names=[n.replace('_B06_', '_hand_') for n in old['joint_names']]
    active=[names.index(n) for n in ACTIVE]
    arm_ids=[[names.index(f'{s}_joint{i}') for i in range(1,8)] for s in 'LR']
    spec=contract();ready=json.loads((ROOT/'configs/SideMoveLabReady.json').read_text())['ready']
    old_arms=[legacy_arm(s,a.device) for s in 'LR'];new_arms=[arm(s,a.device) for s in 'LR']
    output=dict(validated=False,joint_names=names,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                source='Original pose proposals only; new model IK, zero reset velocities, native qualification required',
                holding_height_offset_m=a.holding_height_offset,holding_squeeze_offset_m=a.holding_squeeze_offset,
                holding_left_squeeze_m=a.holding_left_squeeze,
                candidates={},indices={},statistics={})
    for split,count in [('seeds',a.count),('holdout',a.holdout)]:
        output['candidates'][split]=[];output['indices'][split]=[]
        for stage in range(4):
            pool=old[split][stage]
            requested=min(len(pool),count*a.holding_multiplier) if stage==3 else count
            order=torch.randperm(len(pool))
            accepted=[];source_indices=[];attempted=0
            for start in range(0,len(order),512):
                ix=order[start:start+512];s=pool[ix].to(a.device)
                q=s[:,:46].clone()
                valid=torch.ones(len(q),dtype=torch.bool,device=a.device)
                for i in range(2):
                    T,_=old_arms[i].fk_jac(q[:,arm_ids[i]])
                    if stage==3:
                        T[:,2,3]+=a.holding_height_offset
                        squeeze=a.holding_left_squeeze if i==0 and a.holding_left_squeeze is not None else a.holding_squeeze_offset
                        T[:,1,3]+=(-1 if i==0 else 1)*squeeze
                    seed=torch.tensor(ready[stage][i*13:i*13+7],device=a.device).expand(len(q),7)
                    solved,error,rotation=solve_pose(new_arms[i],T,seed,iterations=100)
                    margin=torch.minimum(solved-new_arms[i].lower,new_arms[i].upper-solved).amin(-1)
                    valid &= (error<.001)&(rotation<.01)&(margin>.015)
                    q[:,arm_ids[i]]=solved
                for mimic in spec['mimic_joints']:
                    q[:,names.index(mimic['name'])]=q[:,names.index(mimic['parent'])]*mimic['mult']+mimic['offset']
                target=q[:,active].clone()
                # Contact preload lives in the motor targets, not in the joint
                # angles. Retain the hand commands when retargeting arm poses.
                target[:,7:13]=s[:,92+7:92+13]
                target[:,20:26]=s[:,92+20:92+26]
                box=s[:,118:131].clone();box[:,7:]=0
                if stage==3:box[:,2]+=a.holding_height_offset
                servo=torch.cat((q[:,[names.index(n) for n in ARM_NAMES]],torch.zeros(len(q),14,device=a.device)),-1)
                packed=torch.cat((q,torch.zeros_like(q),target,box,s[:,131:138],s[:,138:144],servo),-1)
                accepted.append(packed[valid].cpu());source_indices.append(ix[valid.cpu()]);attempted+=len(q)
                if sum(len(x) for x in accepted)>=requested:break
            candidates=torch.cat(accepted);indices=torch.cat(source_indices)
            row=dict(attempted=attempted,accepted=len(candidates),requested=requested)
            output['statistics'][f'{split}_stage{stage+1}']=row
            print(split,stage+1,row,flush=True)
            if len(candidates)<requested:raise RuntimeError('Insufficient reachable candidate poses')
            output['candidates'][split].append(candidates[:requested]);output['indices'][split].append(indices[:requested])
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(output,a.output)
    a.output.with_suffix('.json').write_text(json.dumps({k:v for k,v in output.items() if k not in ('candidates','indices')},indent=2)+'\n')


if __name__=='__main__':main()
