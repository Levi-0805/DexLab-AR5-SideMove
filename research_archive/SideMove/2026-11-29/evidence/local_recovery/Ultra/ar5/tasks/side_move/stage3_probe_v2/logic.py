"""Current-box-frame grasp shaping and strict bilateral force success."""
import torch
from ..stage1_probe.logic import realized_velocity_cost, command_limit_cost
from ..lift_probe.logic import failure, motion_gate as original_motion_gate

HOLD_SECONDS = {3: .5}
PALM_WEIGHT_FRACTION = .05


def geometry(pos, rotation, palms, palm_rotation):
    # The native palm collider's inward surface is near local Y=-20 mm.
    face = pos.new_tensor([[0., -.020, .040], [0., -.020, .070], [0., -.020, .100]])
    world = palms[:, :, None] + torch.einsum('nsij,kj->nski', palm_rotation, face)
    local = torch.einsum('nski,nij->nskj', world-pos[:, None, None], rotation)
    goal = pos.new_tensor([[0., .320, -.005], [0., -.320, -.005]])
    error = local-goal[None, :, None]
    residual = (error.abs()-pos.new_tensor([.050, .001, .055])).clamp_min(0.)
    distance = residual.norm(dim=-1)
    select = distance.argmin(-1)
    take = select[..., None, None].expand(-1, -1, 1, 3)
    reach_vector = error.gather(2, take).squeeze(2)
    reach = distance.gather(2, select[..., None]).squeeze(2)
    point = local.gather(2, take).squeeze(2)
    gap = point[:, :, 1].abs()-.320
    front = -palm_rotation[:, :, :, 1]
    inward = rotation[:, None, :, 1]*pos.new_tensor([-1., 1.])[None, :, None]
    cosine = (front*inward).sum(-1).clamp(-1., 1.)
    angle = torch.acos(cosine)
    return reach_vector, reach, gap, cosine, angle


def grip(s):
    under = (s['bottom_load'] > .07*s['weight'][:, None]).all(-1)
    under &= s['bottom_load'].sum(-1) > .60*s['weight']
    under &= (s['finger_count'] >= 1).all(-1)
    palms = (s['palm_load'] > PALM_WEIGHT_FRACTION*s['weight'][:, None]).all(-1)
    return under, palms


def motion_gate(s, stage=3):
    return original_motion_gate(s, 3) & (s['height_gain'] > .065)


def success_gate(s, stage=3):
    return motion_gate(s) & grip(s)[1]


def initial_gate(s, stage=3):
    safe = (s['body_force'] < 1.) & (s['arm_table_force'] < 1.) & (s['hand_table_force'].sum(-1) < 2.)
    under = (s['bottom_load'] > .06*s['weight'][:, None]).all(-1) & (s['finger_count'] >= 1).all(-1)
    # Generated Stage2-compatible low starts; the lift remains unfinished.
    palms = (s['palm_load'] > .02*s['weight'][:, None]).all(-1)
    low = (s['platform_load'] > .10*s['weight']) | (s['clearance'] < -.005)
    return safe & under & palms & low & (s['com_edge'] > .004) & (s['com_edge'] < .14) & \
        (s['tilt'] < .30) & (s['left_gap'] > .015) & (s['speed'] < .10) & (s['spin'] < .7)


def reward(s, joint_velocity, success, failed, stage=3):
    safe = ((s['body_force'] < 2.) & (s['arm_table_force'] < 2.)).float()
    dx = (s['fore_aft'].abs()-.020).clamp_min(0.)
    dy = (s['lateral'].abs()-.025).clamp_min(0.)
    pose = torch.exp(-(dx/.045).square()-(dy/.080).square()-(s['yaw_error']/.7).square())
    pose /= 1.+(s['tilt']/.5).square()
    height = (1.-(s['clearance']-.090).abs()/.180).clamp(0., 1.)
    unload = (1.-s['platform_load']/s['weight']).clamp(0., 1.)
    under = (s['bottom_load']/(.35*s['weight'][:, None])).clamp(0., 1.)
    palm = (s['palm_load']/(.15*s['weight'][:, None])).clamp(0., 1.)
    approach = 1./(1.+(s['reach']/.010).square())
    alignment = torch.exp(-(s['hand_orientation_error']/.30).square())
    object_term = .040*height*pose*(.20+.80*palm.amin(-1))*(.20+.80*under.amin(-1))*safe
    grasp_term = (.005*under.mean(-1)+.005*under.amin(-1)+.025*palm.amin(-1)+.010*palm.mean(-1)+
                  .010*approach.mean(-1)+.005*alignment.mean(-1))*safe
    stable_term = .040*height*unload*under.amin(-1)*palm.amin(-1)*pose*\
        torch.exp(-s['speed']/.12-s['spin']/.7)*safe
    collision = .025*(s['body_force']/10.).clamp(0., 1.)+.025*(s['arm_table_force']/10.).clamp(0., 1.)
    collision += .010*(s['hand_table_force'].sum(-1)/10.).clamp(0., 1.)
    velocity = realized_velocity_cost(s, joint_velocity)
    command = command_limit_cost(s['command_limit_excess'])
    wrist = .003*((.10-s['wrist_margin']).clamp_min(0.)/.10).square().mean(-1)
    thumb = .004*((s['thumb_wall']/(s['thumb_wall']+3.))*(1.-palm)).mean(-1)
    terminal = 40.*success.float()-3.*failed.float()
    value = object_term+grasp_term+stable_term-collision-velocity-command-wrist-thumb-.006+terminal
    progress = (height+unload+under.amin(-1)+palm.amin(-1))/4.
    return value, dict(object=object_term, grasp=grasp_term, stable=stable_term, collision=-collision,
        velocity=-velocity, command=-command, wrist_margin=-wrist, thumb_clearance=-thumb,
        time=torch.full_like(value, -.006), terminal=terminal, progress=progress,
        airborne=((s['clearance'] > .035) & (s['platform_load'] < .05*s['weight'])).float(),
        underside=under.amin(-1), palm=palm.amin(-1), palm_left=palm[:, 0], palm_right=palm[:, 1],
        palm_pair=(s['palm_load'] > .05*s['weight'][:, None]).all(-1).float())
