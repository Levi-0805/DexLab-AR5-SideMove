import json
from types import SimpleNamespace

import torch

from ar5 import ROOT
from ar5.tasks.side_move.joint.ppo import PrivatePolicy
from ar5.tasks.side_move.joint.push_bptt import PushBPTT, analytic_reward, lower_bound, windows


def test_training_windows_do_not_cross_handoffs_and_resets():
    obs = torch.zeros(6, 3, 165)
    obs[:, :, -4] = 1
    obs[2:4, 1, -4] = 0
    boundary = torch.zeros(6, 3, dtype=torch.bool)
    boundary[1, 0] = True
    starts = windows(dict(obs=obs.flatten(0, 1), boundary=boundary.flatten()), 3, 2)
    assert set(starts.tolist()) == {1, 2, 5, 6, 8, 9, 11}


def make_obs(count):
    obs = torch.zeros(count, 165)
    obs[:, 78:81] = torch.tensor([.60, -.28, 1.225])
    obs[:, 81:87] = torch.tensor([1., 0., 0., 1., 0., 0.])
    obs[:, 117:120] = torch.tensor([.905, .4, .9])
    obs[:, 124] = .14
    obs[:, 134] = .2
    obs[:, -4] = 1.
    return obs


def test_decoded_reward_has_native_endpoint_coefficients_and_finite_gradient():
    obs = make_obs(4).requires_grad_()
    actual = analytic_reward(obs, torch.zeros(4, 2), torch.full((4,), 10.), torch.zeros(4, 26))
    com = .02
    near = torch.exp(torch.tensor(-((com-.025)/.04)**2))
    expected = .08*(1-abs(com-.025)/.345) + .015*(1-near) + .02 + .04*near - .006
    torch.testing.assert_close(actual, expected.expand(4))
    grad, = torch.autograd.grad(actual.sum(), obs)
    assert torch.isfinite(grad).all() and grad[:, 79].abs().min() > 0


def test_rollout_backpropagates_and_auxiliary_resume_preserves_private_rng():
    torch.set_num_threads(2)
    n = 32
    policy = PrivatePolicy(165, torch.zeros(26), torch.full((26,), .2))
    scale = torch.ones(4, 26)
    env = SimpleNamespace(num_envs=n, scale=scale, initial_std=.2*scale,
                          base=SimpleNamespace(limits=torch.tensor([[-1., 1.]]*26)))
    cfg = json.loads((ROOT/'configs/SideMovePushBPTT.json').read_text())
    state = torch.get_rng_state()
    aux = PushBPTT(policy, env, cfg, 17)
    assert torch.equal(torch.get_rng_state(), state)
    with torch.no_grad():
        aux.model.net[-1].weight.normal_(std=.01)
    value = aux.imagined_return(make_obs(n), torch.full((n,), 10.))
    grads = torch.autograd.grad(value, tuple(policy.actor.parameters()))
    assert all(torch.isfinite(g).all() for g in grads) and sum(g.norm() for g in grads)>0
    saved = aux.state_dict()
    restored = PushBPTT(policy, env, cfg, 777)
    restored.load_state_dict(saved)
    torch.testing.assert_close(aux.sample(torch.arange(100), 12), restored.sample(torch.arange(100), 12))
    torch.testing.assert_close(value, restored.imagined_return(make_obs(n), torch.full((n,), 10.)))


def test_native_gate_clusters_repeated_transitions_by_world():
    worlds = torch.arange(12).repeat_interleave(4)
    mixed = torch.linspace(-1, 1, 12).repeat_interleave(4)
    assert lower_bound(mixed, worlds, 12) < 0
    assert lower_bound(mixed+2, worlds, 12) > 0
    assert lower_bound(mixed[:8], worlds[:8], 12) is None


def test_candidate_without_native_evidence_restores_actor_and_leaves_ppo_rng_alone():
    torch.set_num_threads(2)
    n = 80
    obs = make_obs(n*8)
    scale = torch.ones(4, 26)
    env = SimpleNamespace(num_envs=n, scale=scale, initial_std=.2*scale,
                          base=SimpleNamespace(limits=torch.tensor([[-1., 1.]]*26)))
    cfg = json.loads((ROOT/'configs/SideMovePushBPTT.json').read_text())
    policy = PrivatePolicy(165, torch.zeros(26), env.initial_std[0])
    aux = PushBPTT(policy, env, cfg, 1)
    with torch.no_grad():
        aux.model.net[-1].weight.normal_(std=.002)
        factor = torch.ones(len(obs))
        dist = policy.distribution(obs, factor)
        actions = dist.sample()
        batch = dict(obs=obs, action=actions, mean=dist.mean, sigma=dist.stddev, logp=dist.log_prob(actions).sum(-1),
                     factor=factor, advantage=torch.zeros(len(obs)), push_context=torch.ones(len(obs), 3))
        before = [p.clone() for p in policy.actor.parameters()]
    rng = torch.get_rng_state()
    report = aux.propose(batch, torch.arange(1, n, 5), dict(clip=.2,target_kl=.025), {})
    assert report['reason'] == 'native_gate' and report['native_lcb_vs_ppo'] == 0.
    assert all(torch.equal(v, p) for v, p in zip(before, policy.actor.parameters()))
    assert torch.equal(torch.get_rng_state(), rng)


def test_bounded_arm_exposes_uncertain_directions_to_a_paired_physical_test():
    from ar5.tasks.side_move.joint.push_bptt import direction_supported
    assert direction_supported('bounded_trial', -.003, -.001, .002)
    assert not direction_supported('superiority', -.003, -.001, .002)
    assert not direction_supported('bounded_trial', -.004, -.001, -.0001)
    assert not direction_supported('bounded_trial', None, None, None)
