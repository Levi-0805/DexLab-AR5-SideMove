"""Whole-hand contact contract: long-finger underside support plus distal thumbs."""
import torch
from .hand_synergy import finger_support,support_quality
from .fourfinger_training import PreparedGraspEnv,finger_reward


def distal_thumb_side(points,forces,box_position,rotation):
    local=torch.einsum('nfki,nij->nfkj',points-box_position[:,None,None],rotation)
    force=torch.einsum('nfki,nij->nfkj',forces,rotation);result=[]
    for hand,sign in enumerate([1.,-1.]):
        sl=slice(hand*17+3,hand*17+5);p=local[:,sl];f=force[:,sl]
        normal=(-sign*f[...,1]).clamp_min(0)
        valid=(p[...,1]-sign*.320).abs()<.016
        valid&=(p[...,0].abs()<.185)&(p[...,2].abs()<.0625)&(normal>.5*f.norm(dim=-1))
        result.append(torch.where(valid,normal,0).sum((1,2)))
    return torch.stack(result,-1)


def wholehand_quality(loads,thumb_load,thumb_q,weight):
    finger=support_quality(loads,weight)
    thumb=(thumb_load>.02*weight[:,None])&(thumb_load<1.5*weight[:,None])
    natural=(thumb_q[:,:,0]>.15)&(thumb_q[:,:,0]<1.25)&(thumb_q[:,:,1]>=0)&(thumb_q[:,:,1]<.65)
    good=finger['qualified'].all(-1)&thumb.all(-1)&natural.all(-1)
    # Reward actual contact, not merely matching an angle or touching with a palm.
    reward=finger_reward(loads,weight)+.06*(thumb_load/(.08*weight[:,None])).clamp(0,1).amin(-1)
    reward-=.04*(thumb_load/weight[:,None]-1).clamp_min(0).mean(-1)
    reward-=.025*(thumb_q[:,:,1]-.65).clamp_min(0).mean(-1)
    return dict(qualified=good,four=finger['qualified'].all(-1),count=finger['count'],thumb=thumb,
                natural=natural,thumb_load=thumb_load,reward=reward)


def measure(env,state):
    from .stage1_probe.scene import contact_points
    b=env.base;n=env.num_envs
    points,force=contact_points(b.scene['box_contact'],n,b.physics_dt)
    loads=finger_support(points,force,b.box.data.root_pos_w,state['R'])
    thumbs=distal_thumb_side(points,force,b.box.data.root_pos_w,state['R'])
    indices=torch.tensor([[b.robot.joint_names.index(f'{s}_hand_Joint{i}') for i in [0,1]] for s in 'LR'],device=env.device)
    q=b.robot.data.joint_pos[:,indices]
    result=wholehand_quality(loads,thumbs,q,state['weight']);result.update(loads=loads,thumb_q=q)
    return result


class WholeHandPreparedEnv(PreparedGraspEnv):
    """Qualified whole-hand warmup, with smooth residual onset and acceleration cap."""
    def __init__(self,native,seeds):
        super().__init__(native,seeds)
        names=[self.base.robot.joint_names[i] for i in self.base.ids]
        self.thumb_columns=torch.tensor([[names.index(f'{s}_hand_Joint{i}') for i in [0,1]] for s in 'LR'],device=self.device)
        self.previous_speed=torch.zeros(self.num_envs,device=self.device)
        self.reset_settling=torch.full((self.num_envs,),25,dtype=torch.long,device=self.device)

    @torch.no_grad()
    def reset(self,seed=None,ids=None,fixed_stage=None):
        result=super().reset(seed=seed,ids=ids,fixed_stage=fixed_stage)
        if hasattr(self,'reset_settling'):
            self.reset_settling[torch.arange(self.num_envs,device=self.device) if ids is None else ids]=25
        if hasattr(self,'previous_speed'):
            self.previous_speed[torch.arange(self.num_envs,device=self.device) if ids is None else ids]=0
        return result

    @torch.no_grad()
    def step(self,action,with_noise_factor=False,*,autoreset=True):
        from .hand_synergy import decode
        from .joint.bootstrap import guards,unguard
        from .joint.state import capture
        b=self.base;old=self.stage.clone();ref=self.reference();target=ref.clone()
        settling=self.reset_settling>0
        ramp=(b.age.float()*.02).clamp(0,1);ramp=ramp*ramp*(3-2*ramp)
        residual=action.tanh()*ramp[:,None]*(~settling)[:,None]
        target[:,self.direct]+=.04*residual[:,:18]
        for h in range(2):
            c=self.fingers[h]
            target[:,c]=decode(.06*residual[:,18+2*h:20+2*h],ref[:,c],self.basis,b.limits[c,0],b.limits[c,1])
        desired=target-b.targets
        rate=torch.full((26,),.35,device=self.device);rate[self.fingers.flatten()]=.30;rate[self.thumb_columns.flatten()]=.20
        delta=desired.clamp(-rate*.02,rate*.02)
        for h in range(2):
            c=self.fingers[h];d=desired[:,c]
            delta[:,c]=d*(.006/d.abs().amax(-1).clamp_min(1e-9)).clamp_max(1)[:,None]
        change=delta-self.prev_delta
        # Uniform contraction preserves the per-hand affine command subspaces.
        factor=(.0008/change.abs().amax(-1).clamp_min(1e-9)).clamp_max(1)
        delta=self.prev_delta+change*factor[:,None]
        b.targets.copy_((b.targets+delta).clamp(b.limits[:,0],b.limits[:,1]))
        original,attempted=guards(self.native)
        try:b.physics()
        finally:unguard(self.native,original)
        self.attempted_writes+=len(attempted);b.age+=1
        s=self.native.state();quality=measure(self.native,s)
        self.reset_settling.sub_(1).clamp_min_(0)
        just_settled=settling&(self.reset_settling==0)
        self.start_z[just_settled]=s['pos'][just_settled,2]
        self.origin[just_settled]=s['pos'][just_settled]
        self.native.goal_pos[just_settled,2]=self.start_z[just_settled]+torch.where(old[just_settled]==2,.06,0.)
        finite=torch.isfinite(b.robot.data.joint_pos).all(-1)&torch.isfinite(s['pos']).all(-1)
        safe=finite&(s['clearance']>.035)&(s['platform_load']<.05*s['weight'])&(s['tilt']<.35)
        safe&=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)
        stable=quality['qualified']&safe&(s['speed']<.08)&(s['spin']<.7)&~settling
        gain=s['pos'][:,2]-self.start_z;self.streak=torch.where(stable,self.streak+1,0)
        lift=(old==2)&(gain>.045)&(self.streak>=25)&(b.age>=175)
        held=self.window.update(safe,stable&(s['speed']<.04),old==3)
        failed=~finite|(s['clearance']<.005)|(s['tilt']>.55)|(s['speed']>.4)|((s['pos']-self.origin).norm(dim=-1)>.2)
        success=(lift|held)&~failed;timeout=b.age>=400
        goal=torch.where(old==2,.06,0.)
        pose=torch.exp(-((gain-goal)/.04).square()-((s['pos'][:,:2]-self.origin[:,:2]).norm(dim=-1)/.04).square())
        reward=quality['reward']*safe+.04*pose*stable-.005
        reward-=.3*(s['speed']/.08-1).clamp_min(0).square().clamp_max(20)+.02*s['spin'].clamp_max(5)
        reward-=.003*residual.square().mean(-1)+.01*(change/.012).square().mean(-1)
        reward=torch.where(settling,torch.zeros_like(reward),reward)
        reward+=8*success.float()-5*failed.float();self.prev_delta.copy_(delta)
        if not torch.isfinite(reward).all():raise RuntimeError('Nonfinite whole-hand reward')
        boundary=success|failed|timeout
        for k in (2,3):
            for i in ((old==k)&boundary).nonzero().flatten().tolist():self.completed.append(dict(stage=k,success=bool(success[i]),seed=int(self.seed_id[i])))
        lifted=(success&(old==2)).nonzero().flatten()
        if len(lifted):
            before=capture(b,lifted);servo=b.servo.capture(lifted).clone()
            self.native.enter(lifted,torch.full_like(lifted,3))
            assert torch.equal(before,capture(b,lifted)) and torch.equal(servo,b.servo.capture(lifted))
            self.hold_reference[lifted]=b.targets[lifted];self.origin[lifted]=s['pos'][lifted];self.start_z[lifted]=s['pos'][lifted,2]
            self.window.reset(lifted);self.streak[lifted]=0
        info=dict(terms={},stage=old,success=success,failed=failed,timeout=timeout,next_noise_factor=self.noise_factor(),
                  settling=settling,four=quality['four'],wholehand=quality['qualified'],thumb_load=quality['thumb_load'],count=quality['count'],speed=s['speed'],gain=gain)
        if autoreset:
            reset=(failed|timeout|(success&(old==3))).nonzero().flatten()
            if len(reset):self.reset(ids=reset)
        return self.observation(),reward,boundary,info
