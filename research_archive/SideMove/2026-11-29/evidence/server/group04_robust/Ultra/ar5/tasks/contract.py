"""Pure task gates, independent of simulator-only sensing availability."""
import math
import torch


def hold_requirement_steps(hold_s, control_dt):
    """Round up to whole control samples; old tasks retain their 0.5 s hold."""
    if not (math.isfinite(hold_s) and math.isfinite(control_dt) and hold_s > 0 and control_dt > 0):
        raise ValueError('Hold duration and control period must be finite and positive')
    return max(1, math.ceil(hold_s / control_dt - 1e-9))

def carry_gate(bilateral, clearance, goal_error, orientation_error, speed, angular_speed, table_force):
    # Filtered normal forces cannot quantify friction-supported payload weight.
    return (bilateral & (clearance>.07) & (goal_error<.03) & (orientation_error<.1745329252)
            & (speed<.08) & (angular_speed<.3) & (table_force<1.))


def carry_conditions(s):
    """Named predicates for diagnostics, with exactly the success thresholds."""
    return {'contact':s['bilateral'], 'clearance':s['clearance']>.07,
            'position':s['goal_error']<.03, 'orientation':s['orientation_error']<.1745329252,
            'speed':s['speed']<.08, 'angular_speed':s['angular_speed']<.3,
            'table':s['table_force']<1.}

def update_hold(hold, gate):
    return torch.where(gate, hold+1, 0)
