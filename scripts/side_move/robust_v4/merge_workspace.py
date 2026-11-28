"""Append qualified XYZ candidates without modifying legacy domain records."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import torch


def merge(old_path, new_path, output):
    old=torch.load(old_path/'starts.pt',map_location='cpu',weights_only=False)
    new=torch.load(new_path/'starts.pt',map_location='cpu',weights_only=False)
    assert not new['report'].get('diagnostic_only_unqualified_controller')
    for key in ['parent_sha256','source_bank_sha256','joint_names','model_sha256','split']:
        assert old['report'][key]==new['report'][key],key
    assert not set(old['report']['counts'])&set(new['report']['counts'])
    result=copy.deepcopy(old)
    result['states']=torch.cat((old['states'],new['states']))
    result['proposals']=torch.cat((old['proposals'],new['proposals']))
    result['canonical']=old['canonical'].clone()
    metadata=copy.deepcopy(new['metadata'])
    ledger=copy.deepcopy(new['report']['ledger'])
    for row in metadata+ledger:
        if row['record_index'] is not None:row['record_index']+=len(old['states'])
    result['metadata']+=metadata
    report=result['report'];report['ledger']+=ledger
    report['counts'].update(new['report']['counts'])
    report['qualification_sha256'].update(new['report']['qualification_sha256'])
    report['workspace_levels']=new['report']['workspace_levels']
    report['bins_by_level']={**{k:8 for k in old['report']['counts']},**new['report']['bins_by_level']}
    report['approach_by_level']={k:new['report']['approach_kind'] for k in new['report']['counts']}
    report['z_semantics']=new['report']['z_semantics']
    report['source_domain_sha256']={str(path):hashlib.sha256((path/'starts.pt').read_bytes()).hexdigest() for path in [old_path,new_path]}
    report['fixed_table_applies_to_levels']=list(old['report']['counts'])
    output.mkdir(parents=True,exist_ok=False)
    torch.save(result,output/'starts.pt')
    (output/'coverage.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    merge(a.old,a.new,a.output)
