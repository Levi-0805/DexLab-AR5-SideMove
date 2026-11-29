"""Auditable reward/exploration changes. Physical gates and physics are untouched."""
import types
import torch


def apply(env, *, repair_insert=False, repair_lift=True, contact_noise=1., dwell_potential=0.):
    from ar5.tasks.side_move.lift_probe import logic as lift
    from ar5.tasks.side_move.stage2_probe import logic as insert
    original_lift, original_insert = lift.reward, insert.reward
    original_state, original_noise, original_advance = env.state, env.noise_factor, env.advance

    def state(self):
        s=original_state()
        f=self.base.scene['box_contact'].data.force_matrix_w[:,0]
        s['left_down_force']=(-f[:,:17,2].sum(-1)).clamp_min(0.)
        return s
    env.state=types.MethodType(state,env)

    if repair_lift:
        def lift_reward(s, velocity, success, failed, stage):
            r,t=original_lift(s,velocity,success,failed,stage)
            if stage==3:
                w=s['weight'][:,None]
                side=(s['side_support_load']/(.03*w)).clamp(0,1).amin(-1)
                near=torch.exp(-s['reach']/.020).amin(-1)
                under=(s['bottom_load']/(.35*w)).clamp(0,1).amin(-1)
                height=(1.-(s['clearance']-.09).abs()/.18).clamp(0,1)
                safe=((s['body_force']<2)&(s['arm_table_force']<2)).float()
                extra={'recovery_height':-.050*height*(1.-side)*safe,
                       'recovery_side':.10*side*under*safe,
                       'recovery_approach':.060*near*under*safe}
                r=r+sum(extra.values());t.update(extra)
            return r,t
        lift.reward=lift_reward

    if repair_insert:
        def insert_reward(s,velocity,success,failed):
            r,t=original_insert(s,velocity,success,failed)
            right=(s['bottom_load'][:,1]/(.12*s['weight'])).clamp(0,1)
            safe=((s['body_force']<2)&(s['arm_table_force']<2)).float()
            pose=torch.exp(-(s['x_error']/.045).square()-(s['yaw']/.20).square())
            extra={'recovery_supported_motion':-(t['lowering']+t['opening'])*(1.-right),
                   'recovery_receiver':.030*right*safe*pose,
                   'recovery_receiver_reach':.020*torch.exp(-s['reach'][:,1]/.040)*safe*pose,
                   'recovery_downward_press':-.020*(s['left_down_force']/s['weight']-1.).clamp(0,10)}
            r=r+sum(extra.values());t.update(extra)
            return r,t
        insert.reward=insert_reward

    if contact_noise!=1.:
        assert 0.<contact_noise<=1.
        def noise(self,s=None):
            s=self.state() if s is None else s
            factor=original_noise(s)
            under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1)
            side=(s['side_support_load']/(.02*s['weight'][:,None])).clamp(0,1).amin(-1)
            air=(s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1)
            return torch.where(self.stage==2,1-(1-contact_noise)*under*side*air,factor)
        env.noise_factor=types.MethodType(noise,env)

    if dwell_potential:
        def advance(self,action):
            old_stage=self.stage.clone()
            previous=dwell_potential*(self.base.dwell.float()/25.).clamp(0,1)
            r,success,failed,timeout,info=original_advance(action)
            following=dwell_potential*(self.base.dwell.float()/25.).clamp(0,1)
            following=torch.where(success|failed|timeout,0.,following)
            extra=torch.where(old_stage==2,.995*following-previous,0.)
            return r+extra,success,failed,timeout,info
        env.advance=types.MethodType(advance,env)
