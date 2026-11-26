"""Audit and publish completed native input artifacts, never create pass labels."""
import argparse,hashlib,json
from pathlib import Path
import torch


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(directory):
    joint=directory/'SideMoveJointSideHold-LabNative.pt'
    push=directory/'SideMovePushUltra-LabNative.pt'
    bank=torch.load(joint,map_location='cpu',weights_only=False)
    course=torch.load(push,map_location='cpu',weights_only=False)
    for path,data,field in ((joint,bank,'bank_sha256'),(push,course,'sha256')):
        assert data.get('physics_validated'),f'{path.name}: native collection incomplete'
        receipt=json.loads(path.with_suffix('.json').read_text())
        assert digest(path)==receipt[field],f'{path.name}: incomplete or changed artifact'
    assert bank['seeds'].shape==(4,8192,144) and bank['holdout'].shape==(4,512,144)
    assert all(torch.isfinite(bank[k]).all() for k in ('seeds','holdout'))
    assert course['source_split']=='train' and course['parent_bank_sha256']==digest(joint)
    assert len(course['history'])==len(course['states'])==len(course['family'])
    assert torch.isfinite(course['states']).all() and torch.isfinite(course['history']).all()
    provenance=bank['qualification_provenance']
    assert provenance['object_writes_after_restore']==0 and provenance['training_holdout_sources_disjoint']
    assert provenance['physics_hz']==200
    counts={split:[len(v.unique()) for v in provenance['source_indices'][split]] for split in ('seeds','holdout')}
    curriculum_sources=course['qualification_provenance']['source_indices']
    return dict(seeds_shape=list(bank['seeds'].shape),holdout_shape=list(bank['holdout'].shape),
                curriculum_counts=torch.bincount(course['family'],minlength=3).tolist(),
                unique_historical_pose_indices=counts,bank_sha256=digest(joint),push_sha256=digest(push),
                curriculum_unique_historical_pose_indices=[len(curriculum_sources[course['family']==k].unique()) for k in range(3)],
                note='Repeated pose sources use new domain draws; source-pose counts are not independent trajectory counts')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    a=p.parse_args();report=audit(a.directory)
    (a.directory/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
