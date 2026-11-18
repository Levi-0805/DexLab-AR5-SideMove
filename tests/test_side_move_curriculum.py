import torch
from ar5.tasks.side_move.joint.bank import ResetBank
from ar5.tasks.side_move.joint.curriculum import PushStarts
from ar5.tasks.side_move.joint.state import STATE_DIM


def test_push_restarts_preserve_provenance_and_native_seed_statistics():
    bank = ResetBank(torch.zeros(4, 64, STATE_DIM), torch.zeros(4, 64, dtype=torch.long))
    rows = torch.randn(48, STATE_DIM)
    past = torch.zeros(48, 12)
    past[:, 8] = torch.arange(1, 49)
    data = dict(parent_bank_sha256='bank',source_split='train',states=rows,history=past,
                family=torch.arange(3).repeat(16))
    starts = PushStarts(data, .4, 'bank')
    batch = bank.sample(1024, fixed_stage=0)
    selected, histories = starts.mix(batch, bank.generator)
    physical, stage, source, index, family = batch
    assert 300 < len(selected) < 520
    assert set(family[selected].tolist()) == {0, 1, 2}
    assert (source[selected] == -2).all()
    assert torch.equal(physical[selected], rows[index[selected]])
    assert torch.equal(histories, past[index[selected]])
    bank.record(stage, source, index, source == -2, family)
    assert bank.stage_episodes[0] == (source == 0).sum()
    assert bank.visits.sum() == (source == 0).sum()
    assert bank.stage_wins.sum() == 0
