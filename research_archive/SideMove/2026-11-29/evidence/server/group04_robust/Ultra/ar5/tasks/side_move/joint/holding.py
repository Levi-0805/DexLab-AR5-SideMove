"""Stage4 retention of the accepted Stage3 grasp, under real contact physics."""
import math
import torch
from ..stage1_probe.logic import realized_velocity_cost, command_limit_cost
from ..lift_probe.logic import grip


CONTRACT = dict(contact='palm_plus_thumb_side_per_hand', seconds=3., valid_fraction=.95,
                max_contact_gap_seconds=.10, xy=.18, height=.12, tilt=.40, yaw=.70,
                speed=.12, spin=.80, hard_speed=.35, hard_spin=2.,clearance=.035, table_weight_fraction=.05)


def gates(s):
    """Separate continuous airborne/safety limits from brief contact chatter."""
    c=CONTRACT
    hard=(s['clearance']>c['clearance'])&(s['platform_load']<c['table_weight_fraction']*s['weight'])
    hard&=(s['body_force']<2.)&(s['arm_table_force']<2.)&(s['hand_table_force'].sum(-1)<3.)
    hard&=(s['xy_drift']<c['xy'])&(s['height_error'].abs()<c['height'])
    hard&=(s['tilt']<c['tilt'])&(s['yaw_error'].abs()<c['yaw'])
    hard&=(s['speed']<c['hard_speed'])&(s['spin']<c['hard_spin'])
    underneath,_=grip(s)
    side=(s['side_support_load']>.015*s['weight'][:,None]).all(-1)
    soft=underneath&side&(s['speed']<c['speed'])&(s['spin']<c['spin'])
    return hard,soft


class HoldWindow:
    """A real 3 s window: >=95% valid samples, no >100 ms invalid run.

    Hard airborne, pose or collision violations erase the entire window.
    So does a long contact gap. Partial reset clears only the selected rows.
    """
    def __init__(self,n,device):
        self.width=150;self.required=math.ceil(self.width*CONTRACT['valid_fraction'])
        self.max_gap=5;self.cursor=0
        self.history=torch.zeros(n,self.width,dtype=torch.bool,device=device)
        self.count=torch.zeros(n,dtype=torch.long,device=device)
        self.elapsed=torch.zeros_like(self.count);self.gap=torch.zeros_like(self.count)

    def reset(self,ids):
        self.history[ids]=False;self.count[ids]=0;self.elapsed[ids]=0;self.gap[ids]=0

    def update(self,hard,soft,active):
        # Keep the global ring alignment when some rows are in other skills.
        good=hard&soft&active
        self.gap=torch.where(active&~good,self.gap+1,0)
        clear=~active|~hard|(self.gap>self.max_gap)
        self.reset(clear.nonzero().flatten())
        valid=active&~clear
        self.count-=self.history[:,self.cursor].long()
        self.history[:,self.cursor]=good&valid
        self.count+=self.history[:,self.cursor].long()
        self.elapsed=torch.where(valid,(self.elapsed+1).clamp_max(self.width),0)
        self.cursor=(self.cursor+1)%self.width
        return valid&good&(self.elapsed>=self.width)&(self.count>=self.required)

    def state_dict(self):
        return dict(cursor=self.cursor,history=self.history.clone(),count=self.count.clone(),
                    elapsed=self.elapsed.clone(),gap=self.gap.clone())

    def load_state_dict(self,state):
        self.cursor=state['cursor']
        for key in ('history','count','elapsed','gap'):getattr(self,key).copy_(state[key])


def noise_factor(s):
    """Keep nonzero exploration; reduce it only after a supported grasp exists."""
    under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1)
    side=(s['side_support_load']/(.04*s['weight'][:,None])).clamp(0,1).amin(-1)
    air=((s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1))
    return 1.-.5*under*side*air


def reward(s,joint_velocity,success,failed):
    """Three bounded terms; preserve the entry pose and bilateral real support."""
    safe=((s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)).float()
    air=(s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1)
    pose=torch.exp(-(s['xy_drift']/.10).square()-(s['height_error']/.10).square()
                   -(s['yaw_error']/.7).square()-(s['tilt']/.5).square())
    under=(s['bottom_load']/(.35*s['weight'][:,None])).clamp(0,1).amin(-1)
    side=(s['side_support_load']/(.06*s['weight'][:,None])).clamp(0,1).amin(-1)
    object_term=.050*air*pose*safe
    grasp_term=(.025*under+.025*side)*safe
    stable_term=.050*air*pose*under*side*torch.exp(-(s['speed']/.12).square()-(s['spin']/.8).square())*safe
    collision=.025*(s['body_force']/10).clamp(0,1)+.025*(s['arm_table_force']/10).clamp(0,1)
    collision+=.010*(s['hand_table_force'].sum(-1)/10).clamp(0,1)
    velocity=realized_velocity_cost(s,joint_velocity)
    command=command_limit_cost(s['command_limit_excess'])
    terminal=40*success.float()-3*failed.float()
    result=object_term+grasp_term+stable_term-collision-velocity-command-.006+terminal
    return result,dict(object=object_term,grasp=grasp_term,stable=stable_term,collision=-collision,
        velocity=-velocity,command=-command,thumb_clearance=torch.zeros_like(result),
        time=torch.full_like(result,-.006),terminal=terminal,progress=(air+pose+under+side)/4,
        airborne=((s['clearance']>.035)&(s['platform_load']<.05*s['weight'])).float(),
        underside=under,palm=(s['palm_load']/(.06*s['weight'][:,None])).clamp(0,1).amin(-1),
        side=side)
