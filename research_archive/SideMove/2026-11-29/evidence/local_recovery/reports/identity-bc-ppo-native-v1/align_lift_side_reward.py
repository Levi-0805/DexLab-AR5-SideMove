"""Align Lift shaping with the EXISTING palm-or-thumb side success contract.
Same group maxima; no new standing-on-table contact income. Never edits gates.
"""
import torch

def install():
 from ar5.tasks.side_move.lift_probe import logic
 original=logic.reward
 def reward(s,velocity,success,failed,stage):
  r,t=original(s,velocity,success,failed,stage)
  if stage!=3:return r,t
  safe=((s['body_force']<2)&(s['arm_table_force']<2)).float();w=s['weight'][:,None]
  side=(s['side_support_load']/(.06*w)).clamp(0,1);under=(s['bottom_load']/(.35*w)).clamp(0,1)
  approach=1/(1+(s['reach']/.045).square());height=(1-(s['clearance']-.09).abs()/.18).clamp(0,1);unload=(1-s['platform_load']/s['weight']).clamp(0,1)
  xy=(s['xy_drift']-.14).clamp_min(0);pose=torch.exp(-(xy/.12).square()-(s['yaw_error']/.7).square())/(1+(s['tilt']/.5).square())
  new_object=t['object']*(.25+.75*side.amin(-1)*under.amin(-1))
  new_grasp=(.025*under.mean(-1)+.025*side.mean(-1)+.010*approach.mean(-1))*safe
  new_stable=.035*height*unload*under.amin(-1)*side.amin(-1)*pose*torch.exp(-s['speed']/.12-s['spin']/.7)*safe
  r=r-t['object']-t['grasp']-t['stable']-t['thumb_clearance']+new_object+new_grasp+new_stable
  t.update(object=new_object,grasp=new_grasp,stable=new_stable,thumb_clearance=torch.zeros_like(r),progress=(height+unload+under.amin(-1)+side.amin(-1))/4)
  return r,t
 logic.reward=reward
