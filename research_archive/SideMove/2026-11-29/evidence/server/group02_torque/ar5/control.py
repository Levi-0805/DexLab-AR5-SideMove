"""Zero-based absolute commands for all 26 independent motors."""
import torch

def absolute_targets(action, scale, limits):
    # Deliberately no previous-target, ready-pose offset or accumulated action.
    return torch.maximum(torch.minimum(action * scale, limits[..., 1]), limits[..., 0])

def gravity_feedforward(gravity, names, active_ids, mimic):
    feed = gravity.clone()
    indices = {name: i for i, name in enumerate(names)}
    for joint in reversed(mimic):
        feed[:, indices[joint['parent']]] += joint['mult'] * feed[:, indices[joint['name']]]
    result = torch.zeros_like(feed)
    result[:, active_ids] = feed[:, active_ids]
    return result
