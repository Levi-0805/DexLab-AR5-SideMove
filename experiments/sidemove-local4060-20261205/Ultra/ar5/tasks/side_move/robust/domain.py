"""Auditable fixed-table domains; no simulator or policy dependencies."""
import torch

LEVELS = ((0., 0.), (.02, 5.), (.05, 10.), (.10, 20.))


def yaw_rotation(yaw):
    c, s = yaw.cos(), yaw.sin()
    result = yaw.new_zeros(*yaw.shape, 3, 3)
    result[..., 0, 0] = result[..., 1, 1] = c
    result[..., 0, 1], result[..., 1, 0] = -s, s
    result[..., 2, 2] = 1
    return result


def sample_offsets(count, level, generator, include_corners=True):
    half_xy, half_yaw = LEVELS[level]
    u = 2*torch.rand(count, 3, generator=generator)-1
    # Explicit corners prevent uniform draws from silently missing boundaries.
    for j in range(min(8, count) if include_corners else 0):
        u[j] = u.new_tensor([1 if j & (1 << k) else -1 for k in range(3)])
    return u*u.new_tensor([half_xy, half_xy, half_yaw])


def spatial_bins(offsets):
    return ((offsets[:, 0] >= 0).long() + 2*(offsets[:, 1] >= 0).long()
            + 4*(offsets[:, 2] >= 0).long())


def set_box_domain(fields, offsets, table, center):
    """Box independently moves on a fixed horizontal table; R/P remain zero."""
    fields = {k: v.clone() for k, v in fields.items()}
    table, center, offsets = [v.to(fields['box']) for v in (table, center, offsets)]
    fields['table'][:, :3] = table
    fields['box'][:, :2] = center[:2]+offsets[:, :2]
    fields['box'][:, 2] = table[2]+.10+.0625
    yaw = torch.deg2rad(offsets[:, 2])
    fields['box'][:, 3:7] = 0
    fields['box'][:, 3], fields['box'][:, 6] = (yaw/2).cos(), (yaw/2).sin()
    fields['box'][:, 7:] = 0
    fields['qd'].zero_()
    return fields


def coverage_rows(level, bins, valid):
    return [dict(level=k, bin=j, proposed=int(((level == k)&(bins == j)).sum()),
                 accepted=int(((level == k)&(bins == j)&valid).sum()))
            for k in sorted(level.unique().tolist()) for j in range(8)]


def can_promote(coverage, chain_rate, worst_bin, old_drop, streak):
    """Engineering promotion thresholds, never a label manufactured by a builder."""
    return (coverage >= .95 and chain_rate >= .80 and worst_bin >= .70
            and old_drop <= .05 and streak >= 3)
