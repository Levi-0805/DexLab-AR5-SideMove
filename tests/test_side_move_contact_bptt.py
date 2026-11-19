import pytest
import torch

from ar5.tasks.side_move.joint.supermimic.adapter import AUX_DIM, rotation6, rotation_exp
from ar5.tasks.side_move.joint.supermimic.contact import ContactAdapter, ContactRewards, fixture_rows
from ar5.tasks.side_move.joint.supermimic.contact_comparison import paired, select_validation
from ar5.tasks.side_move.joint.supermimic.contact_replay import ContactReplay
from ar5.tasks.side_move.joint.supermimic.networks import WorldModel
from ar5.tasks.side_move.kinematics import arm


def frame(n=2):
    ad = ContactAdapter(
        list(range(26)), torch.tensor([[-3.0, 3.0]] * 26), torch.ones(4, 26), arm_step=0.03, hand_step=0.05
    )
    s = torch.zeros(n, 124)
    s[:, 95:101] = rotation6(rotation_exp(torch.tensor([[0.10, 0.0, 0.0]])).expand(n, -1, -1))
    c = torch.zeros(n, 13)
    c[:, 0:3] = torch.tensor([0.45, 0.20, 0.45])
    c[:, 7] = 1
    s[:, 92:95] = torch.tensor([0.2975, -0.15, 0.62])
    f = dict(
        s=s,
        stage=torch.ones(n, dtype=torch.long),
        c=c,
        aux=torch.zeros(n, AUX_DIM),
        ref=torch.zeros(n, 8),
        target=torch.full((n, 26), 0.5),
    )
    return ad, f


def test_motor_targets_move_once_per_control_and_keep_signed_centroids():
    ad, f = frame()
    proposal = torch.ones_like(f['target'], requires_grad=True)
    action = ad.policy_action(f, proposal)
    target, _ = ad.command(action, f['stage'])
    assert ((target - f['target']).abs() <= ad.step_limit).all()
    assert (target[:, 0] < target[:, 7]).all()
    late = dict(f, stage=torch.tensor([2, 3]))
    torch.testing.assert_close(ad.policy_action(late, proposal), proposal)
    ad.absolute_policy = True
    torch.testing.assert_close(ad.policy_action(f, proposal), proposal)
    ad.absolute_policy = False
    action.sum().backward()
    assert (proposal.grad > 0).all()
    mdl = WorldModel(ad, (16, 16), False)
    next_f, *_ = mdl(f, action.detach())
    torch.testing.assert_close(next_f['target'], target)
    delta = torch.zeros(2, ad.delta_dim, requires_grad=True)
    with torch.no_grad():
        delta[:, 118:121] = torch.tensor([-0.08, 0.07, -1.0])
    s = ad.integrate(f['s'], delta)
    torch.testing.assert_close(s[:, 121:124], torch.tensor([[-0.08, 0.07, 0.0]] * 2))
    s[:, 123].sum().backward()
    assert (delta.grad[:, 120] == 1).all()


def test_physical_open_hard_forward_strict_gate_and_soft_derivative():
    ad, f = frame()
    arms = [arm(k, 'cpu') for k in ('L', 'R')]
    rewards = ContactRewards(ad, arms, [0.0] * 9, 0.04)
    f['ref'][:, 7] = arms[1].fk_jac(torch.zeros(2, 7))[0][:, 2, 3] + 0.045
    f['aux'][:, 4] = 1.0
    f['aux'][:, 1] = 14.0
    s = f['s']
    s[:, 107:111] = torch.tensor([2.0, 2.0, 2.0, 2.0])
    s[:, 117] = 5.8
    s[1, 121] = 0.10  # the native support-centroid boundary is strict
    s.requires_grad_()
    action = torch.zeros(2, 26)
    dense, opened, hard, credit = rewards.readout(1, f, action, f['aux'])
    value, latch, gate = rewards.transition(1, f, action, f['aux'])
    assert hard.tolist() == [True, False]
    torch.testing.assert_close(value, dense)
    torch.testing.assert_close(gate, hard.float())
    (
        state,
        terminal,
        _,
    ) = ad.advance_aux(f, s, torch.zeros(2, 5), latch, gate)
    assert state[:, 1].tolist() == [15.0, 0.0]
    assert terminal.tolist() == [40.0, 0.0]
    grad = torch.autograd.grad(credit.sum(), s)[0]
    assert torch.isfinite(grad).all() and grad[:, 107:109].abs().sum() > 0


def test_archive_partitions_sources_and_keeps_native_terminal_windows():
    t, w = 16, 64
    _, f = frame(w)
    data = {k: v.unsqueeze(0).repeat(t, *([1] * v.ndim)) for k, v in f.items()}
    data['stage'][:] = torch.arange(w) % 2
    data['aux'] = data['aux'][:, :, :7]
    data['next_aux'] = data['aux'].clone()
    data['next_s'] = data['s'].clone()
    data['events'] = torch.zeros(t, w, 5)
    data['events'][4:7, :, 0] = 1.0
    data['boundary'] = torch.zeros(t, w, dtype=torch.bool)
    data['boundary'][6] = True
    data['teacher'] = ((torch.arange(w) // 2) % 8 < 3).repeat(t, 1)
    data['valid'] = torch.ones(t, w)
    data['fixture'] = torch.arange(w).repeat(t, 1)
    data['s'][:, :, 0] = data['fixture']
    data['s'][:, :, 1] = torch.arange(t)[:, None]
    data['aux'][3:7, :, 4] = 1
    data['s'][4, :, 107:109] = 2
    replay = ContactReplay(dict(manifest={'train_worlds': 48}, data=data), 'cpu', 12)
    clean = replay.windows(128, 4, stage=1, deterministic_only=True)
    assert (clean['fixture'] < 48).all() and ((clean['fixture'] // 2) % 8 == 6).all()
    assert not clean['teacher'].any()
    assert clean['aux'].shape[-1] == AUX_DIM
    val = replay.validation_window(1, 4, 128, 13)
    assert (val['fixture'] >= 48).all() and val['events'][-1, :, 0].any()
    assert not val['boundary'][:-1].any()
    torch.testing.assert_close(val['s'], replay.validation_window(1, 4, 128, 13)['s'])
    starts = replay.starts(1, 100)
    assert ((starts['s'][:, 0].long() // 2) % 8 == 6).all()
    counts = replay.prioritize_learner_contact()
    assert counts['bilateral'] == 3 and counts['recent_loss'] == 6
    starts = replay.starts(1, 100)
    assert (starts['s'][:, 1] == 4).sum() == 25
    # No contact in the previous episode can classify a freshly reset state as a loss.
    assert replay.actor_contact_pools[1][:, 0].max() == 6
    replay.policy_mode = 5
    legacy = replay.windows(128, 4, stage=1, deterministic_only=True)
    assert ((legacy['fixture'] // 2) % 8 == 5).all() and not legacy['teacher'].any()


def test_hash_splits_keep_duplicate_fixtures_together_and_exclude_holdout():
    rows = torch.arange(1024.0).view(-1, 1)
    data = dict(seeds=torch.cat((rows, rows)).view(1, -1, 1), holdout=rows[:64][None])
    splits = []
    for fold in ('train', 'model_validation', 'policy_validation'):
        idx = fixture_rows(data, 0, fold)
        splits.append(set(data['seeds'][0, idx, 0].tolist()))
    assert all(min(group) >= 64 for group in splits)
    assert not splits[0] & splits[1] and not splits[0] & splits[2] and not splits[1] & splits[2]
    assert len(set.union(*splits)) == 960


def test_native_pairing_rejects_unmatched_starts_and_test_set_selection():
    with pytest.raises(ValueError, match='order'):
        paired({'fixture': torch.tensor([1, 2])}, {'fixture': torch.tensor([2, 1])}, 1)
    with pytest.raises(ValueError, match='validation'):
        select_validation({'baseline': {'fold': 'test'}})
