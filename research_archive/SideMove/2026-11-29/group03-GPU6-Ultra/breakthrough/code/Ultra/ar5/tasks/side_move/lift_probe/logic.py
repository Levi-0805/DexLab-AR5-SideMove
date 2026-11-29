"""Fixed lift and hold objectives. No holding curriculum or potential reward."""
import torch
from ..stage1_probe.logic import realized_velocity_cost, command_limit_cost

HOLD_SECONDS={3:.5,4:3.}
PALM_WEIGHT_FRACTION=.015


def geometry(pos, rotation, palms, palm_rotation):
    # Guide actual palm-face points, not one arbitrary wrist root. Tilting a
    # hand changes its root/side-wall distance even when its palm is touching.
    face=pos.new_tensor([[0.,-.012,.040],[0.,-.012,.070],[0.,-.012,.100]])
    world=palms[:,:,None]+torch.einsum('nsij,kj->nski',palm_rotation,face)
    local=torch.einsum('nski,nij->nskj',world-pos[:,None,None],rotation)
    goal_local=pos.new_tensor([[0.,.320,-.005],[0.,-.320,-.005]])
    errors=local-goal_local[None,:,None]
    residuals=(errors.abs()-pos.new_tensor([.055,.004,.055])).clamp_min(0.)
    distance=residuals.norm(dim=-1);selected=distance.argmin(-1)
    take=selected[...,None,None].expand(-1,-1,1,3)
    error=errors.gather(2,take).squeeze(2)
    residual=distance.gather(2,selected[...,None]).squeeze(2)
    root_goal=pos.new_tensor([[0.,.375,.040],[0.,-.375,.040]])
    desired=pos[:,None]+torch.einsum('nij,sj->nsi',rotation,root_goal)
    hook=torch.diag_embed(pos.new_tensor([[-1.,1.,-1.],[1.,-1.,-1.]]))
    tilt=pos.new_tensor([.5,-.5]);c=tilt.cos();s=tilt.sin()
    rx=pos.new_zeros(2,3,3);rx[:,0,0]=1;rx[:,1,1]=rx[:,2,2]=c;rx[:,1,2]=-s;rx[:,2,1]=s
    goal_R=rotation[:,None]@(rx@hook)[None]
    angle=torch.acos(((palm_rotation*goal_R).sum((-1,-2))-1).div(2).clamp(-1,1))
    chosen=local.gather(2,take).squeeze(2)
    palm_gap=chosen[:,:,1].abs()-.320
    return desired,error,residual,angle,palm_gap


def grip(s):
    # The thumb does not count as an underside long finger. Either one or
    # several of the four long fingers can carry the required genuine load.
    underneath=(s['bottom_load']>.07*s['weight'][:,None]).all(-1)
    underneath&=s['bottom_load'].sum(-1)>.60*s['weight']
    underneath&=(s['finger_count']>=1).all(-1)
    palms=(s['palm_load']>PALM_WEIGHT_FRACTION*s['weight'][:,None]).all(-1)
    return underneath,palms


def motion_gate(s,stage):
    """Physical lift/retention, reported separately from complete palm grip."""
    underneath,_=grip(s)
    safe=(s['body_force']<2.)&(s['arm_table_force']<2.)&(s['hand_table_force'].sum(-1)<3.)
    airborne=(s['clearance']>.035)&(s['platform_load']<.05*s['weight'])
    pose=(s['xy_drift']<(.22 if stage==3 else .12))&(s['height_error'].abs()<(.15 if stage==3 else .10))
    pose&=(s['tilt']<.35)&(s['yaw_error'].abs()<.60)
    stable=(s['speed']<(.12 if stage==3 else .08))&(s['spin']<(.7 if stage==3 else .5))
    return underneath&safe&airborne&pose&stable


def success_gate(s,stage):
    return motion_gate(s,stage)&grip(s)[1]


def initial_gate(s,stage):
    safe=(s['body_force']<1.)&(s['arm_table_force']<1.)&(s['hand_table_force'].sum(-1)<2.)
    if stage==3:
        return safe&(s['com_edge']>.004)&(s['com_edge']<.14)&(s['tilt']<.30)&(s['speed']<.10)&(s['spin']<.7)&\
            (s['bottom_load']>.06*s['weight'][:,None]).all(-1)&(s['finger_count']>=1).all(-1)&\
            ((s['platform_load']>.10*s['weight'])|(s['clearance']<-.005))&(s['left_gap']>.015)
    # Holding starts airborne with genuine bilateral underside support. Palm
    # acquisition remains a policy objective and is required for SUCCESS.
    return motion_gate(s,4)&safe


def failure(s,finite):
    return (~finite|~torch.isfinite(s['pos']).all(-1)|(s['pos'][:,2]<s['height']-.08)|
            (s['tilt']>.75)|(s['xy_drift']>.30)|(s['pos'][:,2]>s['height']+.48)|
            (s['speed']>2.)|(s['spin']>8.))


def reward(s,joint_velocity,success,failed,stage):
    safe=((s['body_force']<2.)&(s['arm_table_force']<2.)).float()
    xy_residual=(s['xy_drift']-(.14 if stage==3 else .04)).clamp_min(0.)
    broad_pose=torch.exp(-(xy_residual/.12).square()-(s['yaw_error']/.7).square())
    broad_pose*=1./(1.+(s['tilt']/.5).square())
    # A direct slope exists from the tipped, table-supported reset. Whole-box
    # clearance is measured from all oriented half extents, not COM height.
    height=(1.-(s['clearance']-.090).abs()/.180).clamp(0.,1.)
    unload=(1.-s['platform_load']/s['weight']).clamp(0.,1.)
    under=(s['bottom_load']/(.35*s['weight'][:,None])).clamp(0.,1.)
    palm=(s['palm_load']/(.06*s['weight'][:,None])).clamp(0.,1.)
    approach=1./(1.+(s['reach']/.045).square())
    if stage==3:
        object_term=(.050*height+.020*unload*height)*broad_pose*safe
    else:
        air=(s['clearance']/.035).clamp(0.,1.)*unload
        object_term=.055*torch.exp(-(s['height_error']/.10).square())*broad_pose*safe*air
    grasp_term=(.025*under.mean(-1)+.025*palm.mean(-1)+.010*approach.mean(-1))*safe
    support=under.amin(-1)*(.25+.75*palm.amin(-1))
    stable_term=(.035 if stage==3 else .050)*height*unload*support*broad_pose*\
        torch.exp(-s['speed']/.12-s['spin']/.7)*safe
    collision=.025*(s['body_force']/10.).clamp(0.,1.)+.025*(s['arm_table_force']/10.).clamp(0.,1.)
    collision+=.010*(s['hand_table_force'].sum(-1)/10.).clamp(0.,1.)
    velocity=realized_velocity_cost(s,joint_velocity)
    command=command_limit_cost(s['command_limit_excess'])
    # A thumb protruding ahead of the palm can block side-wall contact. This
    # small physical clearance signal fades once the palm is actually loaded.
    thumb=s.get('thumb_wall',torch.zeros_like(s['palm_load']))
    thumb_cost=.008*((thumb/(thumb+3.))*(1.-palm)).mean(-1)
    terminal=40.*success.float()-3.*failed.float()
    result=object_term+grasp_term+stable_term-collision-velocity-command-thumb_cost-.006+terminal
    progress=(height+unload+under.amin(-1)+palm.amin(-1))/4.
    return result,dict(object=object_term,grasp=grasp_term,stable=stable_term,collision=-collision,
        velocity=-velocity,command=-command,thumb_clearance=-thumb_cost,time=torch.full_like(result,-.006),terminal=terminal,
        progress=progress,airborne=((s['clearance']>.035)&(s['platform_load']<.05*s['weight'])).float(),
        underside=under.amin(-1),palm=palm.amin(-1))
