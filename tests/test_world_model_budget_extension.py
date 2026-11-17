import hashlib
import importlib.util
from pathlib import Path
import torch
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/side_move/extend_world_model_budget.py'
    spec=importlib.util.spec_from_file_location('wm_budget',path);loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded);return loaded


def test_runtime_extension_preserves_nested_training_state_and_parent(tmp_path):
    helper=module();source=tmp_path/'source';source.mkdir();(source/'model.py').write_text('model unchanged\n')
    saved=dict(manifest=dict(algorithm='supermimic_native_value_bptt_v4',
        config=dict(max_hours=6,updates=4000,wm_lr=.0002,wm_hidden=[1024]*3),
        source_sha256={'model.py':hashlib.sha256((source/'model.py').read_bytes()).hexdigest()}),
        agent=dict(weights=torch.randn(4,8),adam={2:dict(step=torch.tensor(37.),exp_avg=torch.randn(4,8))}),
        bank=dict(generator_state=torch.arange(20,dtype=torch.uint8)),rng=torch.get_rng_state(),
        cuda_rng=[torch.arange(32,dtype=torch.uint8)],iteration=200,samples=6553600,elapsed=1300.)
    parent=tmp_path/'parent.pt';torch.save(saved,parent);before=parent.read_bytes()
    receipt=helper.extend(parent,source,tmp_path/'continued')
    child=torch.load(tmp_path/'continued/seed.pt',weights_only=False)
    assert parent.read_bytes()==before and receipt['preserved']
    assert set(receipt['changes'])=={'updates','max_hours'}
    assert child['manifest']['config']['wm_lr']==.0002
    assert helper.state_hash({k:v for k,v in child.items() if k!='manifest'})==helper.state_hash({k:v for k,v in saved.items() if k!='manifest'})
    with pytest.raises(FileExistsError):helper.extend(parent,source,tmp_path/'continued')
    (source/'model.py').write_text('changed learning code\n')
    with pytest.raises(ValueError,match='Source differs'):helper.extend(parent,source,tmp_path/'wrong-source')
