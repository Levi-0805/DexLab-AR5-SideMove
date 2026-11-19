"""Physics-independent geometry, stage predicates and bounded reward shaping.

Coordinates: +X forward, +Y left, +Z up. Moving right means decreasing Y.
The stage indices in code are 0, 1, 2; reports use stage1, stage2, stage3.
"""
import torch

BOX_HALF = (.1725, .320, .0625)
TABLE_CENTER = (.4525, .20, .45)
TABLE_TOP = .55
RIGHT_EDGE = -.12
GOAL = (.30, 0., .73)
CONTROL_DT = .02
GAMMA = .995
DWELL = (15, 15, 150)
ARM_VELOCITY_LIMIT = 1.5  # The limits actually configured in the PhysX actuators.
HAND_VELOCITY_LIMIT = 2.5
FINGER_LEVER = .135
CONTACT_SPEED_BUDGET = .25  # m/s; .345m transfer takes 1.38s at this speed.
COMMAND_SPEED_BUDGET = .40  # m/s, linearized target slew, not realized velocity.


def progress_pose(s):
    # V6 uses the randomized table as its reference. Legacy snapshots retain
    # their original coordinates so archived experiments remain reproducible.
    start = s.get('stage1_start_y', .20)
    span = s.get('stage1_span', .345)
    progress = ((start-s['pos'][:,1])/span).clamp(0.,1.)
    x_error = s.get('stage1_x_error', s['pos'][:,0]-.30)
    pose = torch.exp(-(x_error/.045).square()
                     -(s['center_height_error']/.035).square()
                     -(s['tilt']/.18).square()-(s['yaw']/.20).square())
    return progress,pose


def hand_geometry(pos, rotation, palms, palm_rotation):
    """Admissible palm corridors attached to the CURRENT box, in its frame.

    The 135mm fingers can push/support over a range of palm offsets. Do not
    reward one arbitrary wrist point, or anchor the receiver height to the
    world/table while the object moves. Platform clearance is measured by real
    contacts separately; it does not silently move this box-relative goal.
    """
    center = pos.new_tensor([[0., .390, .140], [0., -.385, .085]])
    tolerance = pos.new_tensor([[.045, .055, .030], [.045, .015, .025]])
    local = torch.einsum('nsi,nij->nsj', palms-pos[:,None], rotation)
    error = local-center
    residual = (error.abs()-tolerance).clamp_min(0.)
    desired = pos[:,None]+torch.einsum('nij,sj->nsi', rotation, center)
    hook = torch.diag_embed(pos.new_tensor([[-1.,1.,-1.],[1.,-1.,-1.]]))
    desired_rotation = rotation[:,None]@hook[None]
    orientation = torch.acos(((palm_rotation*desired_rotation).sum((-1,-2))-1).div(2).clamp(-1,1))
    return desired, error, residual.norm(dim=-1), orientation


def stage1_scores(s):
    progress, pose = progress_pose(s)
    # Cauchy tails keep approach informative away from the palm corridor.
    near = 1./(1.+(s['reach']/.080).square())
    align = 1./(1.+(s['hand_orientation_error']/.7).square())
    approach = .45*near.sum(-1)+.10*align.mean(-1)
    # Broad pose guidance is independent of speed. Braking is rewarded only
    # near the actual endpoint, rather than throughout the transfer.
    goal_pose = torch.exp(-((s['com_edge']-.025)/.120).square())*pose
    potential = progress*pose+.15*approach+.15*goal_pose
    return progress, pose, approach, goal_pose, potential


def stage1_potential(s, version='v4'):
    if version == 'v7': return torch.zeros_like(s['pos'][:,0])
    if version == 'v6': return stage1_scores(s)[-1]
    progress,pose = progress_pose(s)
    return progress*pose


def potential_difference(previous, current, terminal, gamma=GAMMA):
    return 20.*(gamma*torch.where(terminal,0.,current)-previous)


def push_gate(s):
    safe = (s['body_force'] < 2.) & (s['arm_table_force'] < 2.)
    stable = (s['speed'] < .08) & (s['spin'] < .5) & safe
    right = (s['bottom_load'][:, 1] > .10*s['weight']) & (s['finger_count'][:, 1] >= 1)
    gate = (s['com_edge'] >= .008) & (s['com_edge'] < .065) & right & stable
    gate &= (s['tilt'] < .14) & (s['center_height_error'].abs() < .035)
    return gate & (s['x_error'].abs() < .045) & (s['yaw'].abs() < .18)


def gates(s):
    """Each endpoint requires real support, bounded pose/velocity and no arm assist."""
    safe = (s['body_force'] < 2.) & (s['arm_table_force'] < 2.)
    stable = (s['speed'] < .08) & (s['spin'] < .5) & safe
    bilateral = (s['bottom_load'] > .07*s['weight'][:, None]).all(-1)
    s1 = push_gate(s)
    s2 = (s['left_gap'] > .020) & (s['left_gap'] < .065) & bilateral & stable
    s2 &= (s['roll'] > .035) & (s['tilt'] < .22) & (s['com_edge'] > 0.)
    s2 &= (s['platform_load'] > .15) & (s['support_x'].abs() < .08).all(-1)
    # Palm-to-wall contacts remain an explicit final grip requirement. Do not
    # qualify the old reference's palm-free fingertip hold as the requested grip.
    s3 = bilateral & stable & (s['clearance'] > .07) & (s['platform_load'] < .25)
    s3 &= (s['goal_error'] < .035) & (s['tilt'] < .14) & (s['yaw'].abs() < .18)
    s3 &= (s['bottom_load'].sum(-1) > .70*s['weight'])
    s3 &= (s['finger_count'] >= 2).all(-1) & (s['palm_load'] > .15).all(-1)
    return torch.stack((s1, s2, s3), -1)


def soft_excess(value, budget):
    """Zero through the physical budget, smoothly bounded by one above it."""
    excess = (value.abs()/budget-1.).clamp_min(0.).square()
    return excess/(1.+excess)


def realized_velocity_cost(s, joint_velocity):
    arm_v = torch.cat((joint_velocity[:,:7],joint_velocity[:,13:20]),-1)
    hand_v = torch.cat((joint_velocity[:,7:13],joint_velocity[:,20:26]),-1)
    arm_excess = soft_excess(arm_v,ARM_VELOCITY_LIMIT).mean(-1)
    hand_excess = soft_excess(hand_v,HAND_VELOCITY_LIMIT).mean(-1)
    point_excess = soft_excess(s['contact_speed'],CONTACT_SPEED_BUDGET).mean(-1)
    return .001*(.25*arm_excess+.25*hand_excess+.50*point_excess)


def control_costs(s, target_delta_rad, joint_velocity, dt=CONTROL_DT):
    """Legacy V6 costs; target slew is an RMS ready-FK linearization."""
    velocity_cost = realized_velocity_cost(s,joint_velocity)
    arm_delta = torch.stack((target_delta_rad[:,:7],target_delta_rad[:,13:20]),1)
    point_slew = ((arm_delta*s['arm_levers']).square().sum(-1)).sqrt()/dt
    hand_slew = torch.cat((target_delta_rad[:,7:13],target_delta_rad[:,20:26]),-1)/dt
    command_cost = .0005*(.75*soft_excess(point_slew,COMMAND_SPEED_BUDGET).mean(-1)
                         +.25*soft_excess(hand_slew,HAND_VELOCITY_LIMIT).mean(-1))
    return velocity_cost, command_cost, point_slew


def command_limit_cost(excess_rad):
    """Recovery signal for raw absolute commands hidden by execution clamps.

    Huber is linear outside 50mrad, so an already saturated mean can still
    recover. Inside legal joint bounds the cost is exactly zero. A single
    50/100mrad violation costs .001/.003, without a flat clipped tail.
    """
    x = excess_rad/.050
    return .002*torch.where(x<1.,.5*x.square(),x-.5).sum(-1)


def continuous_reward_v7(s, joint_velocity):
    """Three direct task terms: pose progress, true role contact, endpoint hold.

    No potential, approach, palm orientation, action slew or progress difference
    enters this objective. The full-path goal slope exists from the reset.
    """
    progress,pose = progress_pose(s)
    span = s['stage1_span']
    goal_progress = (1.-(s['com_edge']-.025).abs()/span).clamp(0.,1.)
    near_goal = torch.exp(-((s['com_edge']-.025)/.040).square())*pose
    push = (s['left_push']/(.20*s['weight'])).clamp(0.,1.)
    receive = (s['bottom_load'][:,1]/(.14*s['weight'])).clamp(0.,1.)
    safe = ((s['body_force']<2.) & (s['arm_table_force']<2.)).float()
    pose_reward = .080*goal_progress*pose*safe
    left_reward = .015*push*(1.-near_goal)*safe
    right_reward = .020*receive*safe
    hold_reward = .040*near_goal*receive*torch.exp(-s['speed']/.08-s['spin']/.5)*safe
    dense = pose_reward+left_reward+right_reward+hold_reward
    collision_cost = (.025*(s['body_force']/10.).clamp(0.,1.)
                      +.025*(s['arm_table_force']/10.).clamp(0.,1.)
                      +.010*(s['hand_table_force'].sum(-1)/10.).clamp(0.,1.))
    velocity_cost = realized_velocity_cost(s,joint_velocity)
    limit_cost = command_limit_cost(s['command_limit_excess'])
    penalty = collision_cost+velocity_cost+limit_cost
    result = dense-penalty-.006
    zero = torch.zeros_like(progress)
    terms = dict(progress=progress,potential=zero,movement=zero,pose=pose,goal_progress=goal_progress,
        push=push,receive=receive,pose_reward=pose_reward,left_contact_reward=left_reward,
        right_contact_reward=right_reward,hold_reward=hold_reward,dense=dense,
        penalty=penalty,collision_cost=collision_cost,velocity_cost=velocity_cost,limit_cost=limit_cost,
        right_load_fraction=s['bottom_load'][:,1]/s['weight'],left_push_N=s['left_push'],
        command_clip_fraction=(s['command_limit_excess']>1e-6).float().mean(-1),
        right_wrist_clip_fraction=(s['command_limit_excess'][:,18]>1e-6).float(),
        right_wrist_excess_rad=s['command_limit_excess'][:,18])
    return result,terms


def reward_v7(s, joint_velocity, success, failed):
    result, terms = continuous_reward_v7(s, joint_velocity)
    terms.update(right_opposing_N=s['right_block'], left_arm_margin_rad=s['arm_margin_min'][:,0],
                 right_arm_margin_rad=s['arm_margin_min'][:,1])
    return result + 40.*success.float() - 3.*failed.float(), terms


def reward_v6(s, target_delta_rad, joint_velocity, success, failed, previous_potential):
    if previous_potential is None: raise ValueError('V6 requires the pre-action reset potential')
    progress,pose,approach,goal_pose,potential = stage1_scores(s)
    push = (s['left_push']/(.20*s['weight'])).clamp(0.,1.)
    receive = (s['bottom_load'][:,1]/(.14*s['weight'])).clamp(0.,1.)
    need_receiver = ((progress-.40)/.25).clamp(0.,1.)
    support_gate = 1.-need_receiver+need_receiver*(.2+.8*receive)
    # Explicit goal error cost replaces the old positive parking/contact
    # income. Left pushing force does not multiply object progress: maintaining
    # a high pushing load must not be required to earn the endpoint reward.
    goal_cost = .060*(1.-goal_pose*support_gate)
    stable_target = torch.exp(-((s['com_edge']-.025)/.030).square())*pose*receive
    stable_target *= torch.exp(-s['speed']/.08-s['spin']/.5)
    contact_reward = .002*((1.-progress)*push+receive)*.5
    hold_reward = .080*stable_target
    dense = -goal_cost+contact_reward+hold_reward
    movement = potential_difference(previous_potential,potential,success | failed)
    velocity_cost,command_cost,point_slew = control_costs(s,target_delta_rad,joint_velocity)
    body_cost = .025*(s['body_force']/10.).clamp(0.,1.)
    arm_table_cost = .025*(s['arm_table_force']/10.).clamp(0.,1.)
    hand_table_cost = .010*(s['hand_table_force'].sum(-1)/10.).clamp(0.,1.)
    limit_cost = .006*s['joint_limit_cost']
    # No upper right-load threshold: substantial support is legitimate even
    # halfway through. Only actual unsafe contacts/pose failures are penalized.
    penalty = body_cost+arm_table_cost+hand_table_cost+limit_cost+velocity_cost+command_cost
    result = dense+movement-penalty-.006+40.*success.float()-3.*failed.float()
    terms = dict(progress=progress,potential=potential,approach=approach,pose=pose,
        receive=receive,push=push,object=progress*pose*support_gate,target=stable_target,
        goal_pose=goal_pose,goal_cost=goal_cost,contact_reward=contact_reward,hold_reward=hold_reward,
        dense=dense,movement=movement,penalty=penalty,velocity_cost=velocity_cost,
        command_cost=command_cost,body_cost=body_cost,arm_table_cost=arm_table_cost,
        hand_table_cost=hand_table_cost,limit_cost=limit_cost,
        right_load_fraction=s['bottom_load'][:,1]/s['weight'],
        left_reach_m=s['reach'][:,0],right_reach_m=s['reach'][:,1],
        left_contact_speed_mps=s['contact_speed'][:,0],right_contact_speed_mps=s['contact_speed'][:,1],
        left_command_slew_mps=point_slew[:,0],right_command_slew_mps=point_slew[:,1])
    if 'right_block' in s: terms['right_opposing_N'] = s['right_block']
    if 'arm_margin_min' in s:
        terms.update(left_arm_margin_rad=s['arm_margin_min'][:,0],right_arm_margin_rad=s['arm_margin_min'][:,1])
    return result,terms


def reward(s, previous_progress, action_delta, joint_velocity, success, failed, version='v3', previous_potential=None):
    """Stage1 shaping, with motion income gated by the requested hand roles.

    A modest state reward makes the first-contact problem learnable. Translating
    the box is worth substantially more; near-contact income fades as it moves.
    Every term is bounded. The stable endpoint is paid once and then resets.
    """
    if version == 'v7': return reward_v7(s,joint_velocity,success,failed)
    if version == 'v6':
        return reward_v6(s,action_delta,joint_velocity,success,failed,previous_potential)
    progress,pose = progress_pose(s)
    left_near = torch.exp(-s['reach'][:, 0]/.055)
    right_near = torch.exp(-s['reach'][:, 1]/.055)
    align = torch.exp(-s['hand_orientation_error']/.55)
    push = (s['left_push']/(.20*s['weight'])).clamp(0., 1.)
    receive = (s['bottom_load'][:, 1]/(.14*s['weight'])).clamp(0., 1.)
    # Early pushes on the tabletop are allowed; advancing the COM past the edge
    # earns full credit only with a genuinely loaded right underside contact.
    need_receiver = ((progress-.40)/.25).clamp(0., 1.)
    role_gate = (.20+.80*push)*(1.-need_receiver+need_receiver*receive)
    approach = (.30*left_near+.25*right_near+.15*align.mean(-1)+.15*push+.15*receive)
    object_score = progress*pose*role_gate
    target = torch.exp(-((s['com_edge']-.025)/.030).square())*receive*pose
    stable_target = target*torch.exp(-s['speed']/.08-s['spin']/.5)
    dense = .025*(1.-.8*progress)*approach + .10*object_score + .08*stable_target
    if version in ('v2','v3','v4'):
        tracking = torch.exp(-s['reach'][:,1]/.035)
        approach = .20*left_near+.40*tracking+.10*align.mean(-1)+.10*push+.20*receive
        dense = .025*(1.-.8*progress)*approach+.14*object_score+.04*stable_target
    movement = 5.*(progress-previous_progress).clamp(-.04, .04)*pose*role_gate
    if version == 'v4':
        if previous_potential is None: raise ValueError('V4 requires the actual pre-action reset potential')
        dense = .025*(1-.8*progress)*approach+.07*object_score+.08*stable_target
        movement = potential_difference(previous_potential,progress*pose,success | failed)
    # Penalize unsafe contacts and joint-limit excursions without letting a
    # single impact dominate return variance.
    penalty = .025*(s['body_force']/10.).clamp(0., 1.)
    penalty += .025*(s['arm_table_force']/10.).clamp(0., 1.)
    penalty += .002*joint_velocity.square().mean(-1).clamp_max(5.)
    penalty += .015*action_delta.square().mean(-1).clamp_max(4.)
    penalty += .006*s['joint_limit_cost']
    if version in ('v2','v3','v4'):
        # Before the COM is near the edge, a large upward receiver force lifts
        # and wedges the side instead of allowing a sliding push. Fade this
        # shaping out near the endpoint, where support is the primary goal.
        excess = ((s['bottom_load'][:,1]/s['weight']-.30)/.30).clamp(0,1)
        penalty += .015*excess*(1-progress/.8).clamp(0,1)
    if version in ('v3','v4'):
        penalty += .010*(s['hand_table_force'].sum(-1)/10.).clamp(0,1)
    # 40 exceeds the largest discounted return of parking near the endpoint
    # (dense < .205, gamma=.995 => <39.8 after the time cost).
    result = dense+movement-penalty-.006+40.*success.float()-3.*failed.float()
    terms = dict(progress=progress,potential=progress*pose,approach=approach,pose=pose,receive=receive,
                 push=push, object=object_score, target=stable_target, dense=dense,
                 movement=movement, penalty=penalty)
    return result, terms


def failure(s, q_finite):
    if 'stage1_start_y' in s:
        table = s['table_pos']
        return (~q_finite | ~torch.isfinite(s['pos']).all(-1) |
                (s['pos'][:,2] < s['height']-.09) | (s['tilt']>.55) |
                (s['pos'][:,0] < table[:,0]-.3525) | (s['pos'][:,0] > table[:,0]+.0975) |
                (s['pos'][:,1] < table[:,1]-.55) | (s['pos'][:,1] > table[:,1]+.12) |
                (s['speed']>2.) | (s['spin']>8.))
    return (~q_finite | ~torch.isfinite(s['pos']).all(-1) |
            (s['pos'][:, 2] < TABLE_TOP-.09) | (s['tilt'] > .55) |
            (s['pos'][:, 0] < .10) | (s['pos'][:, 0] > .55) |
            (s['pos'][:, 1] < -.35) | (s['pos'][:, 1] > .32) |
            (s['speed'] > 2.) | (s['spin'] > 8.))
