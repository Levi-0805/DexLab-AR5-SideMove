"""Experimental four-finger measurements and two-dimensional command spaces.

This module is not installed by the training environment. Thumb axes remain
independent. Contact measurements use forces ON the box, not visual proximity.
"""
import torch


def coordinated_basis(*, device='cpu', dtype=torch.float32):
    """Overall curl and redistribution from index/ring to middle/little.

    This interpretable hypothesis follows the measured load imbalance; it
    is not claimed to be a statistically learned PCA result.
    """
    return torch.tensor([[1., -1.], [1., 1.], [1., -1.], [1., 1.]], device=device, dtype=dtype)/2


def finger_support(points, forces, box_position, rotation):
    """Per-hand, per-long-finger underside upward normal load, in newtons.

The native sensor order is L then R, 17 bodies each: palm, four thumb
bodies, then three links for each of Joint2/3/4/5. The classification is
identical to Stage1Env.state; thumbs and sidewall friction are excluded.
    """
    local = torch.einsum('nfwi,nij->nfwj', points-box_position[:, None, None], rotation)
    local_force = torch.einsum('nfwi,nij->nfwj', forces, rotation)
    bottom = ((local[..., 2]+.0625).abs() < .014)
    bottom &= (local[..., 0].abs() < .185) & (local[..., 1].abs() < .333)
    bottom &= local_force[..., 2] > .25*forces.norm(dim=-1)
    up = torch.where(bottom, forces[..., 2].clamp_min(0.), 0.)
    return torch.stack([up[:, i*17+5:i*17+17].reshape(len(up), 4, 3, -1).sum((-1, -2))
                        for i in range(2)], 1)


def support_quality(loads, weight):
    """Conservative research labels; not a replacement for task success gates."""
    threshold = .01*weight[:, None, None]
    count = (loads > threshold).sum(-1)
    total = loads.sum(-1)
    shares = loads/total[..., None].clamp_min(1e-8)
    effective = total.square()/loads.square().sum(-1).clamp_min(1e-8)
    # Equal force is unnecessary, but a token contact must not excuse one
    # finger taking almost all the load.
    qualified = (count == 4) & (shares.amax(-1) < .55)
    qualified &= total > .07*weight[:, None]
    return dict(count=count, total=total, dominant_share=shares.amax(-1),
                effective_fingers=effective, qualified=qualified)


def proposed_support_reward(left_loads, weight, stages, airborne_safe):
    """Uninstalled Lift/Hold reward prototype, for subsequent PPO experiments.

    Force measurements are privileged simulation reward inputs, not new
    deployable observations. Push/Insert receive no extra reward here.
    Reward weakest-finger support and load sharing, not just total force.
    """
    fractions = left_loads/weight[:, None].clamp_min(.1)
    total = fractions.sum(-1)
    coverage = (fractions/.04).clamp(0, 1).amin(-1)
    effective = total.square()/fractions.square().sum(-1).clamp_min(1e-8)
    support = (total/.35).clamp(0, 1)
    dominant = fractions.amax(-1)/total.clamp_min(1e-8)
    reward = .02*coverage+.01*support*(effective/4)-.015*support*(dominant-.45).clamp_min(0)
    active = ((stages == 2) | (stages == 3)) & airborne_safe
    return reward*active


def fit_pca(commands):
    """Fit only to qualified demonstration commands; split by trajectory first."""
    if commands.ndim != 2 or commands.shape[1] != 4 or len(commands) < 8:
        raise ValueError('Need at least eight four-joint demonstration commands')
    if not torch.isfinite(commands).all():
        raise ValueError('Nonfinite demonstration')
    mean = commands.mean(0)
    _, singular, vectors = torch.linalg.svd(commands-mean, full_matrices=False)
    basis = vectors[:2].T
    variance = singular.square()
    return dict(mean=mean, basis=basis, explained_variance=variance[:2].sum()/variance.sum().clamp_min(1e-12))


def decode(latent, mean, basis, low, high):
    """One uniform contraction keeps decoded commands inside the affine plane.

Independent clipping of the four joints would leave the learned 2-D space.
    """
    delta = latent@basis.T
    room = torch.where(delta >= 0, high-mean, mean-low)
    factor = (room/delta.abs().clamp_min(1e-12)).amin(-1).clamp(0, 1)
    return mean+delta*factor[..., None]
