"""Extend runtime budgets while proving all checkpoint training state is preserved.

The original checkpoint is immutable. The copied seed checkpoint has an explicit
parent receipt and updated runtime budget metadata, so the learner's strict
source/config resume checks remain enabled. No learning hyperparameter changes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def state_hash(value):
    digest=hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor=item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype,tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item,dict):
            for key in sorted(item,key=repr):visit(key);visit(item[key])
        elif isinstance(item,(tuple,list)):
            digest.update(type(item).__name__.encode())
            for sub in item:visit(sub)
        else:digest.update(repr((type(item).__name__,item)).encode())
    visit(value);return digest.hexdigest()


def extend(checkpoint,source,output,hours=28.,updates=30000):
    torch.set_num_threads(2);output.mkdir(parents=True,exist_ok=True)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    old=saved['manifest'];cfg=dict(old['config'],max_hours=hours,updates=updates)
    changes={key:dict(before=old['config'].get(key),after=value) for key,value in cfg.items() if old['config'].get(key)!=value}
    if set(changes)-{'max_hours','updates'}:raise ValueError('Only runtime budget extension is allowed')
    if old['algorithm']!='supermimic_native_value_bptt_v4':raise ValueError('Expected V4 checkpoint')
    actual={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in old['source_sha256']}
    if actual!=old['source_sha256']:raise ValueError('Source differs from parent checkpoint')
    before=state_hash({k:v for k,v in saved.items() if k!='manifest'})
    receipt=dict(parent_checkpoint=str(checkpoint),parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        iteration=saved['iteration'],samples=saved['samples'],elapsed=saved['elapsed'],
        changes=changes,parent_manifest=old,preserved_training_state_sha256=before,
        preservation='Models, actors, critics, optimizers, moments, counters, bank and RNG; replay refills as in normal resume')
    saved['manifest']=dict(old,config=cfg,budget_extension={k:v for k,v in receipt.items() if k!='parent_manifest'})
    target=output/'seed.pt';temporary=output/'seed.pt.tmp'
    if target.exists():raise FileExistsError('Refusing to overwrite an existing continuation seed')
    torch.save(saved,temporary)
    reloaded=torch.load(temporary,map_location='cpu',weights_only=False)
    after=state_hash({k:v for k,v in reloaded.items() if k!='manifest'})
    if before!=after:raise AssertionError('Training state changed during budget extension')
    temporary.replace(target);receipt['roundtrip_training_state_sha256']=after;receipt['preserved']=True
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (output/'continuation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--hours',type=float,default=28.)
    parser.add_argument('--updates',type=int,default=30000)
    args=parser.parse_args();result=extend(args.checkpoint,args.source,args.output,args.hours,args.updates)
    print(json.dumps({k:result[k] for k in ('iteration','samples','elapsed','changes','preserved')}))
