"""Versioned, per-control-step shaping; no simulator imports or hidden state.

V2 keeps position guidance independent of the orientation error, makes the
lift bonus decline above its intended height, and removes the 4 cm dead zone
from holding guidance. Strict carry success is deliberately unchanged.
"""
import torch


def hold_potential_delta(previous, current, required, gamma, terminal):
    """Discounted potential difference; absorbing terminal states have zero potential."""
    before = (previous.float()/required).clamp(0, 1)
    after = (current.float()/required).clamp(0, 1)
    after = torch.where(terminal, torch.zeros_like(after), after)
    return gamma*after-before


def carry_terms(state, revision="legacy-v1"):
    s = state
    contact = s['bilateral'].float()
    height = (s['clearance'] / .10).clamp(0, 1)
    if revision == "legacy-v1":
        return {
            'contact': contact,
            'lift': height * contact,
            'goal': torch.exp(-s['goal_error']/.05) * torch.exp(-s['orientation_error']/.3)
                    * contact * (s['clearance'] > .02),
            'orientation': torch.zeros_like(height),
            'stable': torch.exp(-5*s['speed']-s['angular_speed']) * contact
                      * (s['goal_error'] < .04),
        }
    if revision not in ("pose-guided-v2", "hold-guided-v3", "precision-hold-v4"):
        raise ValueError(f"Unknown identified reward revision: {revision}")
    airborne = (s['clearance']/.03).clamp(0, 1) * contact
    upright = torch.exp(-s['orientation_error']/.5)
    overshoot = torch.exp(-(s['clearance']-.10).clamp_min(0)/.05)
    terms = {
        'contact': contact,
        'lift': height * upright * overshoot * contact,
        # Position remains informative even while the box is rotated.
        'goal': torch.exp(-s['goal_error']/.15) * airborne,
        # Separate squared-angle penalty, as in upstream BoxLift. This task
        # uses full quaternion error, not only box tilt about the vertical.
        'orientation': -s['orientation_error'].square() * airborne,
        'stable': torch.exp(-s['goal_error']/.06 - s['orientation_error']/.3
                            - 5*s['speed'] - s['angular_speed']) * airborne,
    }
    if revision in ('hold-guided-v3', 'precision-hold-v4'):
        # Each scale is a strict success tolerance, not an arbitrary unit.
        angle = s['orientation_error']/.1745329252
        terms['orientation'] = -(-torch.expm1(-angle.square()))*airborne
        error = ((s['goal_error']/.03).square() + angle.square()
                 + (s['speed']/.08).square() + (s['angular_speed']/.3).square())
        terms['stable'] = torch.exp(-.5*error)*airborne
    if revision == 'precision-hold-v4':
        distance = s['goal_error']
        pose = torch.exp(-.5*((distance/.05).square()+angle.square()))*airborne
        approach = 1-.75*pose
        # Functional products preserve exactly the same reward values and also
        # allow the super branch's BPTT to differentiate through these terms.
        terms['contact'] = terms['contact'] * approach
        terms['lift'] = terms['lift'] * approach
        terms['goal'] = (.25*torch.exp(-distance/.15)+.75*torch.exp(-distance/.03))*airborne
        quiet = .5*(torch.exp(-.5*(s['speed']/.04).square())
                    + torch.exp(-.5*(s['angular_speed']/.15).square()))
        terms['stable'] = pose*quiet
    return terms
