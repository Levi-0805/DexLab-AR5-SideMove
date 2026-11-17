import copy
import json
from pathlib import Path
import pytest
import torch
from torch import nn

from ar5.tasks.side_move.joint.supermimic.adapter import (
    Adapter, STATE_DIM, AUX_DIM, POLICY_DIMS, POLICY_INDICES, OBS_SCHEMA,
    rotation6, matrix6, rotation_exp, rotation_log)
from ar5.tasks.side_move.joint.supermimic.networks import WorldModel, Norm, fixed_parameters
from ar5.tasks.side_move.joint.supermimic.agent import Agent, lambda_returns
from ar5.tasks.side_move.joint.supermimic.replay import Replay
from ar5.tasks.side_move.joint.holding import HoldWindow


@pytest.fixture(autouse=True)
def small_cpu_pool():
    torch.set_num_threads(2); torch.manual_seed(123)


def fixture(n=32):
    adapter = Adapter(list(range(26)), torch.tensor([[-3., 3.]] * 26), torch.ones(4, 26))
    s = torch.zeros(n, STATE_DIM)
    s[:, 92:95] = torch.tensor([.3, .2, .6125])
    s[:, 95:101] = torch.tensor([1., 0., 0., 1., 0., 0.])
    c = torch.zeros(n, 13); c[:, :3] = torch.tensor([.45, .2, .45]); c[:, 3] = 1; c[:, 7:] = 1
    ref = torch.zeros(n, 8); ref[:, :3] = s[:, 92:95]; ref[:, 3:6] = s[:, 92:95]
    return adapter, dict(s=s, c=c, ref=ref, aux=torch.zeros(n, AUX_DIM), stage=torch.arange(n) % 4)


def test_stage_specific_contract_removes_onehot_fk_and_irrelevant_process_columns():
    a, f = fixture()
    assert sum(OBS_SCHEMA.values()) == 93
    assert POLICY_DIMS == (85, 85, 87, 89)
    for k, dim in enumerate(POLICY_DIMS):
        assert a.observation(f, k).shape == (32, dim)
        assert a.critic_input(f, k).shape == (32, dim + 46)
        assert len(set(POLICY_INDICES[k])) == dim
    original = a.observation(f)
    # Scene translations must disappear from relative geometry and goals.
    shift = torch.tensor([2., -3., .1])
    moved = {key: value.clone() for key, value in f.items()}
    moved['s'][:, 92:95] += shift; moved['c'][:, :3] += shift
    moved['ref'][:, :3] += shift; moved['ref'][:, 3:6] += shift
    moved['ref'][:, 7] += shift[2]
    # The Stage2 reference palm height is intentionally in the fixed robot frame.
    torch.testing.assert_close(a.observation(moved)[:, :90], original[:, :90], atol=1e-6, rtol=0)


def test_so3_integration_and_derivatives_are_finite_including_zero_rotation():
    vector = torch.tensor([[0., 0., 0.], [.01, -.2, .3]], requires_grad=True)
    R = rotation_exp(vector)
    torch.testing.assert_close(R @ R.transpose(-1, -2), torch.eye(3).expand(2, 3, 3), atol=1e-6, rtol=0)
    torch.testing.assert_close(rotation_log(R), vector, atol=1e-6, rtol=0)
    torch.testing.assert_close(matrix6(rotation6(R)), R, atol=1e-6, rtol=0)
    R.sum().backward(); assert torch.isfinite(vector.grad).all()


def test_analytic_command_matches_native_absolute_clamp_and_recovers_saturation():
    a, f = fixture(); action = torch.full((32, 26), 4., requires_grad=True)
    command, cost = a.command(action, f['stage'])
    assert torch.equal(command, torch.full_like(command, 3.))
    cost.sum().backward(); assert (action.grad > 0).all()


def test_predicted_holding_window_matches_native_hard_soft_history():
    a, f = fixture(8); f['stage'].fill_(3)
    native = HoldWindow(8, 'cpu')
    for t in range(190):
        hard = torch.ones(8, dtype=torch.bool); soft = torch.ones_like(hard)
        if t % 41 == 0: hard[0] = False
        if t % 23 == 0: soft[1] = False
        if 30 <= t % 50 < 37: soft[2] = False
        p = torch.zeros(8, 5); p[:, 0] = hard & soft; p[:, 2] = hard; p[:, 3] = soft
        aux, terminal, _ = a.advance_aux(f, f['s'], p)
        won = native.update(hard, soft, torch.ones_like(hard))
        torch.testing.assert_close(aux[:, 5], native.elapsed.float(), atol=2e-4, rtol=0)
        torch.testing.assert_close(aux[:, 6], native.gap.float(), atol=2e-4, rtol=0)
        torch.testing.assert_close(aux[:, 7:], torch.roll(native.history, -native.cursor, 1).float(), atol=2e-4, rtol=0)
        assert torch.equal(terminal > 20, won)
        f = dict(f, aux=aux)


def test_dwell_boundary_and_timeout_never_bootstrap_successor_value():
    r = torch.tensor([[40., 1.], [2., 3.]])
    done = torch.tensor([[1., 0.], [0., 1.]])
    v = torch.tensor([[0., 0.], [100., 4.], [10000., 10000.]])
    result = lambda_returns(r, done, v)
    assert result[0, 0] == 40 and result[1, 1] == 3
    a, f = fixture(); f['aux'][:, 1] = a.dwell[f['stage']] - 1
    p = torch.zeros(32, 5); p[:, 0] = 1
    _, terminal, done = a.advance_aux(f, f['s'], p)
    assert (terminal[f['stage'] != 3] == 40).all()
    assert (done[f['stage'] != 3] == 1).all()


def record(frame):
    n = len(frame['s'])
    return dict(frame, next_s=frame['s'].clone(), action=torch.zeros(n, 26),
                dense=torch.zeros(n), events=torch.zeros(n, 5), boundary=torch.zeros(n, dtype=torch.bool),
                valid=torch.ones(n))


def test_replay_wrap_never_splices_time_and_validation_worlds_are_disjoint():
    _, f = fixture(20); replay = Replay(9, 20, 'cpu', .2)
    for t in range(23):
        row = record(f); row['dense'] = torch.arange(20).float() + t * 100
        replay.add(row)
    for validation in (False, True):
        window = replay.windows(256, 8, validation)
        torch.testing.assert_close(window['dense'][1:] - window['dense'][:-1], torch.full((7, 256), 100.))
        worlds = window['dense'].remainder(100)
        assert (worlds >= 16).all() if validation else (worlds < 16).all()


def config():
    p = Path(__file__).resolve().parents[1] / 'configs/SideMoveJointSuperMimic.json'
    return dict(json.loads(p.read_text()), wm_hidden=[32, 32], amp=False,
                wm_batches=1, wm_batch_size=16, wm_window=4, imagination_horizon=4,
                imagination_batch_size=16, critic_epochs=1)


def test_model_windows_include_terminal_transition_but_mask_all_later_labels():
    a, f = fixture(20); cfg = config(); agent = Agent(a, torch.zeros(4, 26), torch.ones(4, 26)*.1, cfg, 'cpu')
    replay = Replay(9, 20, 'cpu', .2)
    row = record(f); row['boundary'].fill_(True)
    for _ in range(8): replay.add(row)
    w = replay.windows(16, 4)
    loss = agent.model_loss(w)[0]
    w['dense'][1:] = 1e5; w['next_s'][1:] += 99
    torch.testing.assert_close(agent.model_loss(w)[0], loss)
    w['dense'][0] = 1e5
    assert agent.model_loss(w)[0] > loss + 1e6


def test_freezing_parameters_preserves_world_model_input_gradients():
    a, f = fixture(); model = WorldModel(a, (32, 32), False)
    with torch.no_grad(): model.dynamics.weight.normal_(0, .01)
    action = torch.randn(32, 26, requires_grad=True)
    with fixed_parameters(model):
        predicted, _, _, _ = model(f, action)
        predicted['s'][:, :26].sum().backward()
    assert action.grad.norm() > 0 and torch.isfinite(action.grad).all()
    assert all(p.grad is None for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())


def test_actor_update_uses_action_derivatives_and_does_not_update_world_model():
    a, f = fixture(40); cfg = config()
    agent = Agent(a, torch.zeros(4, 26), torch.ones(4, 26)*.1, cfg, 'cpu')
    class DifferentiableDynamics(nn.Module):
        def __init__(self): super().__init__(); self.gain = nn.Parameter(torch.tensor(.1))
        def forward(self, frame, action):
            s = frame['s'] + torch.cat((action*self.gain, torch.zeros(len(action), STATE_DIM-26)), -1)
            reward = action[:, 0] * self.gain
            return dict(frame, s=s), reward, torch.zeros_like(reward), torch.zeros(len(action), 6)
    agent.model = DifferentiableDynamics()
    replay = Replay(9, 40, 'cpu')
    for _ in range(8): replay.add(record(f))
    initial = [copy.deepcopy(p.actor.state_dict()) for p in agent.bundle.policies]
    for p in agent.bundle.policies:
        with torch.no_grad(): p.critic[-1].weight.zero_(); p.critic[-1].bias.zero_()
    stats = agent.improve(replay)
    assert len(stats) == 4 and all(r['accepted'] and r['actor_gradient_norm'] > 0 for r in stats.values())
    assert agent.model.gain == .1 and agent.model.gain.grad is None
    for k, policy in enumerate(agent.bundle.policies):
        assert policy.actor[-1].bias[0] > initial[k]['6.bias'][0]
    saved = copy.deepcopy(agent.state_dict())
    agent.load_state_dict(saved)
    assert all(len(opt.state) > 0 for opt in agent.actor_opts + agent.critic_opts)


def test_running_norm_rejects_nonfinite_values_without_changing_moments():
    norm = Norm(2); norm.update(torch.ones(8, 2)); old = copy.deepcopy(norm.state_dict())
    with pytest.raises(FloatingPointError): norm.update(torch.full((8, 2), float('nan')))
    for key, value in norm.state_dict().items(): torch.testing.assert_close(value, old[key])


def test_model_statistics_continue_adapting_after_the_initial_collection_phase():
    norm = Norm(1)
    norm.count.fill_(2_100_000); norm.mean.zero_()
    norm.update(torch.full((1000, 1), 2.))
    assert norm.count == 2_101_000 and norm.mean > 0
    a, _ = fixture()
    model = WorldModel(a, (32, 32, 32), False)
    assert sum(isinstance(layer, nn.SiLU) for layer in model.trunk) == 3
