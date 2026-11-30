"""Audit rollout baselines without treating FP32 batch rounding as corruption."""
import torch


def audit_values(stored, recomputed, value_scale=1.):
    # PopArt de-normalization can cancel near zero. Different GEMM batch sizes
    # then differ in absolute error even for identical weights and inputs.
    # Bound that error in value units, while retaining the relative check.
    scale = torch.as_tensor(value_scale, device=stored.device).abs().clamp(1., 10.)
    tolerance = 2e-5 * scale + 1e-4 * recomputed.abs()
    error = (stored - recomputed).abs()
    if not bool((torch.isfinite(error) & (error <= tolerance)).all()):
        raise RuntimeError(f'Corrupted rollout critic baseline: max error {float(error.max())}')
    return float(error.max())
