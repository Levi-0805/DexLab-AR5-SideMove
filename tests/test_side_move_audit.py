import pytest
import torch
from ar5.tasks.side_move.audit import audit_values


def test_batch_rounding_near_zero_is_allowed_but_reward_overwrite_is_detected():
    actual = torch.tensor([0., 10., -5.])
    assert audit_values(actual + 1.1444091796875e-5, actual, 4.) < 2e-5
    with pytest.raises(RuntimeError, match='critic baseline'):
        audit_values(torch.tensor([.489, .489, .489]), actual, 4.)
    with pytest.raises(RuntimeError, match='critic baseline'):
        audit_values(torch.full_like(actual, float('nan')), actual)
