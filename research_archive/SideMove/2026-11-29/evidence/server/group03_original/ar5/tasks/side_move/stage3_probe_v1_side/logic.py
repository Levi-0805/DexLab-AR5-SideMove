"""Keep V1 shaping and motion gates; accept the native thumb side support."""
import torch
from ..lift_probe.logic import (HOLD_SECONDS, geometry, initial_gate, failure,
                               reward, motion_gate, success_gate as palm_success_gate)

SIDE_WEIGHT_FRACTION = .015


def side_contacts(local_points, local_forces):
    """Return palm and thumb side-wall loads, excluding long-finger contacts.

    Inputs are real contact points/normal forces in the current box frame,
    ordered as 17 bodies per hand with 16 contact points per body.
    """
    palms, thumbs = [], []
    for i, sign in enumerate((1., -1.)):
        sl = slice(i*17, i*17+5)
        points, force = local_points[:,sl], local_forces[:,sl]
        normal = (-sign*force[...,1]).clamp_min(0.)
        valid = ((points[...,1]-sign*.320).abs()<.016) & (points[...,2].abs()<.078)
        valid &= normal>.50*force.norm(dim=-1)
        load = torch.where(valid,normal,0.)
        palms.append(load[:,0].sum(-1))
        thumbs.append(load[:,1:].sum((1,2)))
    return torch.stack(palms,-1), torch.stack(thumbs,-1)


def success_gate(s, stage=3):
    if stage != 3:
        raise ValueError('The V1 side-support correction is exclusive to Stage3')
    side = (s['side_support_load']>SIDE_WEIGHT_FRACTION*s['weight'][:,None]).all(-1)
    return motion_gate(s,3) & side
