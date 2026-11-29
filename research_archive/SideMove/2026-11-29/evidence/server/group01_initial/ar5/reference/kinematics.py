"""Batched arm IK; ported from DexLab-OpenArm heavy_rule_kinematics.py (MIT)."""

import torch


class TensorArm:
    def __init__(self, kinematics, device="cpu", dtype=torch.float32):
        self.dtype, self.device = dtype, device
        self.chain = [
            (
                torch.as_tensor(t, device=device, dtype=dtype),
                i,
                (
                    torch.as_tensor(a, device=device, dtype=dtype)
                    if a is not None
                    else None
                ),
            )
            for t, i, a, _ in kinematics.chain
        ]
        self.lower = torch.as_tensor(kinematics.lo, device=device, dtype=dtype) + 0.01
        self.upper = torch.as_tensor(kinematics.hi, device=device, dtype=dtype) - 0.01

    def fk_jac(self, q):
        n = q.shape[0]
        T = torch.eye(4, device=q.device, dtype=q.dtype).expand(n, 4, 4).clone()
        axes, pivots = [], []
        for fixed, index, axis in self.chain:
            T = T @ fixed
            if index is None:
                continue
            axes.append((T[:, :3, :3] @ axis).clone())
            pivots.append(T[:, :3, 3].clone())
            a = q[:, index]
            c, s = a.cos(), a.sin()
            x, y, z = axis
            skew = torch.stack((x * 0, -z, y, z, x * 0, -x, -y, x, x * 0)).reshape(3, 3)
            R = (
                c[:, None, None] * torch.eye(3, device=q.device, dtype=q.dtype)
                + s[:, None, None] * skew
                + (1 - c)[:, None, None] * torch.outer(axis, axis)
            )
            step = torch.eye(4, device=q.device, dtype=q.dtype).expand(n, 4, 4).clone()
            step[:, :3, :3] = R
            T = T @ step
        axes = torch.stack(axes, 1)
        pivots = torch.stack(pivots, 1)
        J = torch.cat(
            (
                torch.cross(
                    axes, T[:, :3, 3, None].transpose(1, 2) - pivots, dim=-1
                ).transpose(1, 2),
                axes.transpose(1, 2),
            ),
            1,
        )
        return T, J

    def solve(self, seed, position, rotation, iterations=12, rotation_weight=None):
        q = seed.clone()
        if rotation_weight is None:
            rotation_weight = torch.full(
                (len(q),), 0.20, device=q.device, dtype=q.dtype
            )
        eye = torch.eye(6, device=q.device, dtype=q.dtype)
        for _ in range(iterations):
            T, J = self.fk_jac(q)
            er = 0.5 * sum(
                torch.cross(T[:, :3, i], rotation[:, :3, i], dim=-1) for i in range(3)
            )
            error = torch.cat(
                (position - T[:, :3, 3], rotation_weight[:, None] * er), -1
            )
            J = J.clone()
            J[:, 3:] *= rotation_weight[:, None, None]
            mobility = (
                (torch.minimum(q - self.lower, self.upper - q) / 0.15)
                .clamp(0.02, 1)
                .square()
            )
            WJt = mobility[:, :, None] * J.transpose(1, 2)
            dq = (
                WJt @ torch.linalg.solve(J @ WJt + 2e-5 * eye, error[..., None])
            ).squeeze(-1)
            q = (q + dq.clamp(-0.14, 0.14)).clamp(self.lower, self.upper)
        T, _ = self.fk_jac(q)
        return q, (T[:, :3, 3] - position).norm(dim=-1)


def smooth(x):
    x = x.clamp(0, 1)
    return x * x * x * (10 - 15 * x + 6 * x * x)
