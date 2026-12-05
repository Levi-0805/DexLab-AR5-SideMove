"""Supported XYZ domains, keeping table XY independent of box XY.

Offsets are X, Y, Yaw degrees, Z. Z is realized by support height,
never by suspending the box. Levels are proposals, not reachability claims.
"""
import torch
from .domain import set_box_domain

WORKSPACE_LEVELS = {
    4: (.05, 10., .01),
    5: (.05, 10., .02),
    6: (.075, 10., .02),
    7: (.10, 10., .02),
    8: (.15, 15., .05),
    9: (.20, 15., .10),
}
PROGRESSION = (1, 2, 4, 5, 6, 7, 8, 9)


def sample_offsets(count, level, generator, include_corners=True):
    xy, yaw, z = WORKSPACE_LEVELS[level]
    u = 2*torch.rand(count, 4, generator=generator)-1
    for j in range(min(16, count) if include_corners else 0):
        u[j] = u.new_tensor([1 if j & (1 << k) else -1 for k in range(4)])
    return u*u.new_tensor([xy, xy, yaw, z])


def spatial_bins(offsets):
    return sum((offsets[:, k] >= 0).long()*(1 << k) for k in range(4))


def set_workspace_domain(fields, offsets, table, center):
    result = set_box_domain(fields, offsets[:, :3], table, center)
    height = offsets[:, 3].to(result['box'])
    result['box'][:, 2] += height
    result['table'][:, 2] += height
    return result


def next_level(level, levels):
    index = PROGRESSION.index(level)
    target = PROGRESSION[index+1] if index+1 < len(PROGRESSION) else None
    return target if target in levels else None
