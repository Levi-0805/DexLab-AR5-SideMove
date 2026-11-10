"""Fixed, bounded Stage2 reward in physical coordinates; no potential reward."""
import torch
from ..stage1_probe.logic import realized_velocity_cost, command_limit_cost

DWELL = 15


def geometry(pos, rotation, palms, palm_rotation):
    # Palms above the underside: the long fingers curl down and in by 135 mm.
    local_goal = pos.new_tensor([[0., .340, .0725], [0., -.340, .0725]])
    local = torch.einsum('nsi,nij->nsj', palms-pos[:, None], rotation)
    error = local-local_goal
    tolerance = pos.new_tensor([[.035, .012, .012], [.045, .035, .030]])
    residual = (error.abs()-tolerance).clamp_min(0.)
    goal = pos[:, None]+torch.einsum('nij,sj->nsi', rotation, local_goal)
    hook = torch.diag_embed(pos.new_tensor([[-1., 1., -1.], [1., -1., -1.]]))
    desired_R = rotation[:, None]@hook[None]
    angle = torch.acos(((palm_rotation*desired_R).sum((-1, -2))-1).div(2).clamp(-1, 1))
    return goal, error, residual.norm(dim=-1), angle


def natural_open(s):
    return ((s['left_gap'] > .018) & (s['roll'] > .04) &
            (s['right_down'] > .010) & (s['bottom_load'][:, 1] > .10*s['weight']) &
            (s['platform_load'] > .10*s['weight']) & (s['left_up_force'] < .10*s['weight']) &
            (s['bottom_load'][:, 0] < .03*s['weight']))


def initial_gate(s):
    return ((s['com_edge'] >= .008) & (s['com_edge'] < .065) &
            (s['left_gap'] > -.003) & (s['left_gap'] < .015) & (s['tilt'] < .10) &
            (s['bottom_load'][:, 1] > .10*s['weight']) & (s['finger_count'][:, 1] >= 1) &
            (s['bottom_load'][:, 0] < .03*s['weight']) &
            (s['platform_load'] > .20*s['weight']) & (s['speed'] < .05) & (s['spin'] < .3) &
            (s['body_force'] < 1.) & (s['arm_table_force'] < 1.) &
            (s['hand_table_force'].sum(-1) < 1.))


def success_gate(s, opened):
    bilateral = (s['bottom_load'] > s['weight'][:, None]*s['pos'].new_tensor([.07, .10])).all(-1)
    return (opened & bilateral & (s['finger_count'] >= 1).all(-1) &
            (s['support_x'].abs() < .10).all(-1) &
            (s['left_gap'] > .020) & (s['left_gap'] < .065) &
            (s['right_down'] > .015) & (s['right_down'] < .085) &
            (s['roll'] > .04) & (s['tilt'] < .23) &
            (s['com_edge'] > .004) & (s['com_edge'] < .120) &
            (s['platform_load'] > .10*s['weight']) &
            (s['speed'] < .08) & (s['spin'] < .5) &
            (s['x_error'].abs() < .045) & (s['yaw'].abs() < .18) &
            (s['body_force'] < 2.) & (s['arm_table_force'] < 2.) &
            (s['hand_table_force'].sum(-1) < 3.))


def reward(s, joint_velocity, success, failed):
    # Three bounded groups have comparable maxima. Geometry uses the current
    # box frame; table support excludes a free-flight gap shortcut.
    gap = (1.-(s['left_gap']-.040).abs()/.040).clamp(0., 1.)
    edge = torch.exp(-((s['com_edge']-.075)/.090).square())
    pose = torch.exp(-(s['x_error']/.045).square()-(s['yaw']/.20).square())
    if 'height' in s:
        pivot_z = s['height']+.0625*torch.cos(s['roll'])-s['com_edge']*torch.sin(s['roll'])
        pose *= torch.exp(-((s['pos'][:,2]-pivot_z)/.020).square())
    pivot = (s['platform_load']/(.12*s['weight'])).clamp(0., 1.)
    gap_gate = ((s['left_gap']-.006)/.022).clamp(0., 1.)
    align = 1./(1.+(s['hand_orientation_error'][:, 0]/.7).square())
    reach = 1./(1.+(s['reach'][:, 0]/.050).square())
    left = (s['bottom_load'][:, 0]/(.12*s['weight'])).clamp(0., 1.)
    right = (s['bottom_load'][:, 1]/(.12*s['weight'])).clamp(0., 1.)
    opened = s['natural_open_history'].float()
    lowering = (s['right_down']/.015).clamp(0., 1.)
    no_left_jack = (1.-s['left_up_force']/(.15*s['weight'])).clamp(0., 1.)
    route = torch.maximum(opened, lowering*no_left_jack)
    object_term = .040*gap*edge*pose*pivot*route
    insertion_term = .040*reach*align*gap_gate*pose*opened
    # Curved finger pads can carry genuine underside-normal load at the box
    # edge. A fabricated minimum inward contact centroid would reject those
    # grasps; the contact-point bottom-plane/normal and long-finger tests apply.
    contact_term = .030*left*gap_gate*opened+.003*right
    stable_term = .030*gap*left*right*torch.exp(-s['speed']/.08-s['spin']/.5)*pose*pivot*opened
    velocity = realized_velocity_cost(s, joint_velocity)
    collision = .025*(s['body_force']/10.).clamp(0., 1.)+.025*(s['arm_table_force']/10.).clamp(0., 1.)
    collision += .010*(s['hand_table_force'].sum(-1)/10.).clamp(0., 1.)
    command = command_limit_cost(s['command_limit_excess'])
    terminal = 40.*success.float()-3.*failed.float()
    result = object_term+insertion_term+contact_term+stable_term-collision-velocity-command-.006+terminal
    progress = (gap+gap_gate*reach+gap_gate*left)/3.
    return result, dict(object=object_term, insertion=insertion_term, contact=contact_term,
                        stable=stable_term, collision=-collision, velocity=-velocity,
                        command=-command, time=torch.full_like(result, -.006), terminal=terminal,
                        progress=progress, gap_score=gap, left_support=left, right_support=right)
