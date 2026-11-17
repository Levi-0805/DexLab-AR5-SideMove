"""Private dynamics must isolate gradients, Adam moments and real-data moments."""
import copy
import torch

from test_side_move_supermimic import fixture, record, config
from ar5.tasks.side_move.joint.supermimic.agent import Agent
from ar5.tasks.side_move.joint.supermimic.replay import Replay


def private_agent():
    adapter, frame = fixture(80)
    cfg = dict(config(), wm_scope='per_stage', wm_sampling='balanced', wm_batches=4,
               wm_max_batches=4, wm_adaptive_batches=False)
    return Agent(adapter, torch.zeros(4, 26), torch.ones(4, 26)*.1, cfg, 'cpu'), frame


def test_private_members_isolate_weights_normalizers_and_adam():
    torch.set_num_threads(2)
    agent, frame = private_agent()
    members = agent.model.members
    for left, right in zip(members, members[1:]):
        for p, q in zip(left.parameters(), right.parameters()):
            torch.testing.assert_close(p, q)
            assert p.data_ptr() != q.data_ptr()
        assert left.in_norm.mean.data_ptr() != right.in_norm.mean.data_ptr()
    row = record(frame)
    for k in range(4): row['s'][row['stage'] == k, 0] = k
    agent.observe(row, 64)
    assert [float(m.in_norm.count) for m in members] == [16] * 4
    assert len({float(m.in_norm.mean[0]) for m in members}) == 4
    replay = Replay(8, 80, 'cpu', .2)
    for _ in range(8): replay.add(row)
    before = [copy.deepcopy(m.state_dict()) for m in members]
    loss = agent.model_loss(replay.windows(16, 4, stage=2), stage=2)[0]
    loss.backward(); agent.model_opts[2].step()
    assert len(agent.model_opts[2].state) > 0
    assert all(len(agent.model_opts[k].state) == 0 for k in (0, 1, 3))
    assert any(not torch.equal(v, members[2].state_dict()[key]) for key, v in before[2].items())
    for k in (0, 1, 3):
        for key, value in before[k].items(): torch.testing.assert_close(members[k].state_dict()[key], value)


def test_balanced_budget_is_total_and_private_resume_is_exact():
    torch.set_num_threads(2)
    agent, frame = private_agent(); row = record(frame)
    replay = Replay(8, 80, 'cpu', .2)
    for _ in range(8):
        replay.add(row); agent.observe(row, replay.train_worlds)
    metrics = agent.fit(replay)
    assert metrics['wm_fit_batches'] == 4
    assert metrics['wm_updates_by_stage'] == [1] * 4
    assert len(metrics['wm_ready_by_stage']) == 4
    assert set(metrics['wm_by_stage']) == {0, 1, 2, 3}
    restored, _ = private_agent(); restored.load_state_dict(copy.deepcopy(agent.state_dict()))
    assert restored.model_updates_by_stage == [1] * 4
    for key, value in agent.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[key], value)
    assert [len(opt.state) for opt in restored.model_opts] == [len(opt.state) for opt in agent.model_opts]


def test_private_mixed_route_preserves_action_derivatives_and_ready_gate():
    torch.set_num_threads(2)
    agent, frame = private_agent()
    for k, model in enumerate(agent.model.members):
        with torch.no_grad(): model.dynamics.weight.normal_(0, .01 * (k + 1))
    action = torch.randn(80, 26, requires_grad=True)
    mixed = agent.model(frame, action)[0]['s']
    for k in range(4):
        mask = frame['stage'] == k; sub = {key: value[mask] for key, value in frame.items()}
        expected = agent.model.for_stage(k)(sub, action[mask])[0]['s']
        torch.testing.assert_close(mixed[mask], expected)
    mixed[:, :26].sum().backward()
    assert torch.isfinite(action.grad).all() and (action.grad.norm(dim=-1) > 0).all()
    replay = Replay(8, 80, 'cpu', .2)
    for _ in range(8): replay.add(record(frame))
    result = agent.improve(replay, [False, False, True, False])
    assert set(result) == {2}
    assert agent.policy_updates[0] == agent.policy_updates[1] == agent.policy_updates[3] == 0
