"""One fixed reward: acquire palms from a genuine insertion endpoint, then lift."""
import torch
from ..stage3_probe_v2.logic import geometry, grip, motion_gate, success_gate
from ..lift_probe.logic import failure
from ..stage1_probe.logic import realized_velocity_cost, command_limit_cost

HOLD_SECONDS = {3: .5}


def initial_gate(s, stage=3):
    # Necessary static Stage2 conditions; the producer additionally certifies
    # natural opening, right lowering and the complete 15-frame success dwell.
    under = (s['bottom_load'] > s['weight'][:, None]*s['pos'].new_tensor([.07, .10])).all(-1)
    under &= (s['finger_count'] >= 1).all(-1) & (s['support_x'].abs() < .10).all(-1)
    safe = (s['body_force'] < 2.) & (s['arm_table_force'] < 2.) & (s['hand_table_force'].sum(-1) < 3.)
    return under & safe & (s['platform_load'] > .10*s['weight']) & \
        (s['left_gap'] > .020) & (s['left_gap'] < .065) & (s['roll'] > .04) & (s['tilt'] < .23) & \
        (s['com_edge'] > .004) & (s['com_edge'] < .120) & (s['speed'] < .08) & (s['spin'] < .5) & \
        (s['x_error'].abs() < .045) & (s['yaw'].abs() < .18)


def thumb_clearance(pos, rotation, palms, palm_rotation, thumb_tips):
    front = palms+torch.einsum('nsij,j->nsi', palm_rotation, pos.new_tensor([0., -.020, .070]))
    inward = rotation[:, None, :, 1]*pos.new_tensor([-1., 1.])[None, :, None]
    projection = ((thumb_tips-front[:, :, None])*inward[:, :, None]).sum(-1)
    # A pad radius is included so a protruding tip cannot masquerade as clear.
    return -projection.amax(-1)-.008


def reward(s, joint_velocity, success, failed, stage=3):
    safe = ((s['body_force'] < 2.) & (s['arm_table_force'] < 2.)).float()
    dx = (s['fore_aft'].abs()-.020).clamp_min(0.)
    # Real motion after reset may recenter a lifted box. Reset never does so.
    dy = (s['lateral'].abs()-.120).clamp_min(0.)
    pose = torch.exp(-(dx/.045).square()-(dy/.120).square()-(s['yaw_error']/.7).square())
    pose /= 1.+(s['tilt']/.5).square()
    height = (1.-(s['clearance']-.090).abs()/.180).clamp(0., 1.)
    unload = (1.-s['platform_load']/s['weight']).clamp(0., 1.)
    under = (s['bottom_load']/(.35*s['weight'][:, None])).clamp(0., 1.)
    palm = (s['palm_load']/(.10*s['weight'][:, None])).clamp(0., 1.)
    alignment = torch.exp(-(s['hand_orientation_error']/.30).square())
    thumb = torch.sigmoid(s['thumb_clearance']/.015)
    # The nonzero floor permits lifting from zero initial palm load. Real
    # bilateral palms still unlock most lift income and all stable income.
    object_term = .050*height*pose*(.35+.65*palm.amin(-1))*safe
    grasp_term = (.012*under.mean(-1)+.006*under.amin(-1)+.012*palm.mean(-1)+
                  .018*palm.amin(-1)+.010*alignment.mean(-1)+
                  .012*thumb.mean(-1)*(.25+.75*under.amin(-1)))*safe
    # A constant distance slope stays informative well before first contact;
    # unlike a wide Cauchy bonus, it does not nearly saturate in the gap.
    approach_cost = .020*(s['reach']/.050).clamp(0., 2.).mean(-1)
    stable_term = .040*height*unload*under.amin(-1)*palm.amin(-1)*pose*\
        torch.exp(-s['speed']/.12-s['spin']/.7)*safe
    collision = .025*(s['body_force']/10.).clamp(0., 1.)+.025*(s['arm_table_force']/10.).clamp(0., 1.)
    collision += .010*(s['hand_table_force'].sum(-1)/10.).clamp(0., 1.)
    wrist = .006*((.20-s['wrist_margin']).clamp_min(0.)/.20).square().mean(-1)
    velocity = realized_velocity_cost(s, joint_velocity)
    command = command_limit_cost(s['command_limit_excess'])
    terminal = 40.*success.float()-3.*failed.float()
    value = object_term+grasp_term+stable_term-approach_cost-collision-wrist-velocity-command-.006+terminal
    palm_progress = .50*palm.amin(-1)+.25*palm[:, 0]+.25*palm[:, 1]
    progress = (height+unload+under.amin(-1)+palm_progress)/4.
    return value, dict(object=object_term, grasp=grasp_term, stable=stable_term, approach=-approach_cost,
        collision=-collision, wrist_margin=-wrist, velocity=-velocity, command=-command,
        time=torch.full_like(value, -.006), terminal=terminal, progress=progress,
        airborne=((s['clearance'] > .035) & (s['platform_load'] < .05*s['weight'])).float(),
        underside=under.amin(-1), palm=palm.amin(-1), palm_left=palm[:, 0], palm_right=palm[:, 1],
        thumb_clearance=thumb.mean(-1), palm_pair=(s['palm_load'] > .05*s['weight'][:, None]).all(-1).float())
