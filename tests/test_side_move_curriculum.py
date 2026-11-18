import torch
from ar5.tasks.side_move.joint.bank import ResetBank
from ar5.tasks.side_move.joint.curriculum import PushStarts
from ar5.tasks.side_move.joint.ppo import IndependentBundle
from ar5.tasks.side_move.joint.state import STATE_DIM
from ar5.tasks.side_move.joint.supermimic.adapter import OBS_DIM, POLICY_DIMS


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


def test_compact_ppo_uses_stage_specific_actor_and_original_critic():
    torch.set_num_threads(2)
    ready = torch.zeros(4,26)
    std = torch.ones_like(ready)
    full = IndependentBundle(165, ready, std, std)
    compact = IndependentBundle(165+OBS_DIM, ready, std, std, compact_actor=True)
    obs=torch.randn(8,165)
    obs[:,-4:]=torch.eye(4).repeat(2,1)
    augmented=torch.cat((obs[:,:-4],torch.randn(8,OBS_DIM),obs[:,-4:]),-1)
    assert [p.actor[1].in_features for p in compact.policies] == list(POLICY_DIMS)
    torch.testing.assert_close(compact.value(augmented),full.value(obs),rtol=0,atol=0)
    other=augmented.clone()
    other[:,:161]+=100
    torch.testing.assert_close(compact.act(other,torch.ones(8),True)[0],
                               compact.act(augmented,torch.ones(8),True)[0],rtol=0,atol=0)
