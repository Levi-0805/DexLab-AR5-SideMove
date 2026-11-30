import torch
from ar5.tasks.side_move.hand_synergy import finger_support, support_quality, fit_pca, decode, coordinated_basis, proposed_support_reward


def test_four_long_fingers_excludes_thumb_sidewall_and_downward_force():
    points = torch.zeros(1, 34, 1, 3)
    points[..., 2] = -.0625
    forces = torch.zeros_like(points)
    forces[:, [5, 8, 11, 14], :, 2] = 1.
    forces[:, 1:5, :, 2] = 100.  # thumb cannot substitute for long fingers
    forces[:, 22, :, 2] = -100.  # force away from underside is not support
    points[:, 25, :, 2] = 0.
    forces[:, 25, :, 2] = 100.  # sidewall contact cannot count as underside
    loads = finger_support(points, forces, torch.zeros(1, 3), torch.eye(3)[None])
    assert torch.equal(loads, torch.tensor([[[1., 1., 1., 1.], [0., 0., 0., 0.]]]))


def test_token_contacts_cannot_qualify_single_finger_support():
    loads = torch.tensor([[[7., .11, .11, .11], [1., 1., 1., 1.]]])
    result = support_quality(loads, torch.tensor([9.81]))
    assert result['count'].tolist() == [[4, 4]]
    assert result['qualified'].tolist() == [[False, True]]


def test_pca_reconstruction_and_bounded_decode_stay_in_two_dimensional_plane():
    generator = torch.Generator().manual_seed(42)
    basis = torch.tensor([[1., -1.], [1., -1.], [1., 1.], [1., 1.]])/2
    commands = .7+torch.randn(100, 2, generator=generator)@basis.T*.2
    fit = fit_pca(commands)
    z = (commands-fit['mean'])@fit['basis']
    assert torch.allclose(z@fit['basis'].T+fit['mean'], commands, atol=1e-6)
    decoded = decode(z*100, fit['mean'], fit['basis'], torch.zeros(4), torch.ones(4)*1.57)
    assert decoded.min() >= -1e-6 and decoded.max() <= 1.570001
    residual = decoded-fit['mean']
    assert torch.allclose(residual@fit['basis']@fit['basis'].T, residual, atol=1e-6)


def test_interpretable_latents_and_stage_gated_reward():
    basis = coordinated_basis()
    assert torch.allclose(basis.T@basis, torch.eye(2))
    assert (basis[:, 0] > 0).all()
    assert basis[:, 1].tolist() == [-.5, .5, -.5, .5]
    loads = torch.tensor([[4., 0., 0., 0.], [2., 2., 0., 0.], [1., 1., 1., 1.]])
    for stage in [2, 3]:
        r = proposed_support_reward(loads, torch.ones(3)*9.81, torch.full((3,), stage), torch.ones(3, dtype=torch.bool))
        assert r[2] > r[1] > r[0]
    for stage in [0, 1]:
        assert proposed_support_reward(loads, torch.ones(3)*9.81, torch.full((3,), stage), torch.ones(3, dtype=torch.bool)).eq(0).all()
    assert proposed_support_reward(loads, torch.ones(3)*9.81, torch.full((3,), 2), torch.zeros(3, dtype=torch.bool)).eq(0).all()
