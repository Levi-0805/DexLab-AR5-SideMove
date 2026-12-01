"""Transfer a measured whole-hand teacher into V4 without changing its arm heads."""
import types
import torch
from .wholehand import measure
from .hand_synergy import coordinated_basis,decode
from .joint.holding import HoldWindow


@torch.no_grad()
def initialize_hand_heads(bundle,observations,targets,scale,hand_columns):
    """Teacher target initialization, not incompatible 192D/165D weight concatenation.

    Only the twelve hand output rows are changed in Lift/Hold. All hidden
    features, normalizers, arm rows and Push/Insert policies remain exact.
    """
    stages=observations[:,-4:].argmax(-1);out={}
    arms=torch.tensor([i for i in range(26) if i not in hand_columns.tolist()],device=observations.device)
    before=bundle.act(observations,torch.ones(len(observations),device=observations.device),True)[0].clone()
    for k in (2,3):
        sample=targets[stages==k]
        if len(sample)<16:raise ValueError('Insufficient qualified teacher samples for stage '+str(k))
        center=sample.median(0).values
        head=bundle.policies[k].actor[-1]
        head.weight[hand_columns]=0.;head.bias[hand_columns]=center[hand_columns]/scale[k,hand_columns]
        out[str(k)]=dict(samples=len(sample),target_rad=center.cpu().tolist())
    after=bundle.act(observations,torch.ones(len(observations),device=observations.device),True)[0]
    assert torch.equal(before[:,arms],after[:,arms]),'Hand transfer changed arm output'
    assert torch.equal(before[stages<2],after[stages<2]),'Hand transfer changed Push/Insert'
    return out


class WholeHandController:
    def __init__(self,env,centers):
        self.env=env;b=env.base;d=env.device;n=env.num_envs
        names=[b.robot.joint_names[i] for i in b.ids]
        self.fingers=torch.tensor([[names.index(f'{s}_hand_Joint{i}') for i in range(2,6)] for s in 'LR'],device=d)
        self.thumbs=torch.tensor([[names.index(f'{s}_hand_Joint{i}') for i in [0,1]] for s in 'LR'],device=d)
        self.basis=coordinated_basis(device=d)
        self.centers=torch.tensor([centers[str(k)]['target_rad'] for k in (2,3)],device=d)
        self.streak=torch.zeros(n,dtype=torch.long,device=d)
        self.window=HoldWindow(n,d)
        self.previous_delta=torch.zeros(n,26,device=d)
        self.attempted_writes=0;self.latest={}
        self.original_enter=env.enter;self.original_advance=env.advance
        env.enter=types.MethodType(lambda _,ids,stages:self.enter(ids,stages),env)
        env.advance=types.MethodType(lambda _,action:self.advance(action),env)
        # Slow acquisition has more time, but every full-chain test retains
        # all failures/timeouts and the original geometric success predicates.
        env.max_steps[2]=600

    def enter(self,ids,stages):
        self.original_enter(ids,stages)
        self.streak[ids]=0;self.window.reset(ids);self.previous_delta[ids]=0

    def state_dict(self):
        return dict(streak=self.streak.clone(),window=self.window.state_dict(),previous_delta=self.previous_delta.clone())

    def load_state_dict(self,x):
        self.streak.copy_(x['streak']);self.window.load_state_dict(x['window']);self.previous_delta.copy_(x['previous_delta'])

    @torch.no_grad()
    def command(self,action):
        e=self.env;b=e.base;active=e.stage>=2;desired=action*e.scale[e.stage]
        desired=desired.clamp(b.limits[:,0],b.limits[:,1])
        center=self.centers[(e.stage-2).clamp(0,1)]
        for h in range(2):
            c=self.fingers[h];latent=(desired[:,c]-center[:,c])@self.basis
            projected=decode(latent,center[:,c],self.basis,b.limits[c,0],b.limits[c,1])
            desired[:,c]=torch.where(active[:,None],projected,desired[:,c])
            c=self.thumbs[h]
            # A bounded natural region; physical distal contact still decides success.
            lo=desired.new_tensor([.15,.03]);hi=desired.new_tensor([1.25,.64])
            desired[:,c]=torch.where(active[:,None],desired[:,c].clamp(lo,hi),desired[:,c])
        delta=desired-b.targets;rate=delta.new_full((26,),.6)
        rate[self.fingers.flatten()]=.4;rate[self.thumbs.flatten()]=.35
        delta=delta.clamp(-rate*.02,rate*.02)
        change=delta-self.previous_delta
        factor=(.0012/change.abs().amax(-1).clamp_min(1e-9)).clamp_max(1)
        delta=self.previous_delta+change*factor[:,None]
        self.previous_delta.copy_(torch.where(active[:,None],delta,torch.zeros_like(delta)))
        return torch.where(active[:,None],(b.targets+delta)/e.scale[e.stage],action)

    def advance(self,action):
        from .joint.bootstrap import guards,unguard
        e=self.env;stage=e.stage.clone();raw=action*e.scale[stage]
        raw_excess=(raw-raw.clamp(e.base.limits[:,0],e.base.limits[:,1])).abs()
        executed=self.command(action)
        original,attempted=guards(e)
        try:r,old_success,failed,timeout,info=self.original_advance(executed)
        finally:unguard(e,original)
        self.attempted_writes+=len(attempted)
        s=info['state'];quality=measure(e,s)
        safe=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)&(s['tilt']<.35)
        airborne=(s['clearance']>.035)&(s['platform_load']<.05*s['weight'])
        good=quality['qualified']&safe&airborne&(s['speed']<.08)&(s['spin']<.7)
        self.streak=torch.where(good,self.streak+1,0)
        held=self.window.update(safe&airborne,good&(s['speed']<.04),stage==3)
        success=torch.where(stage==2,old_success&(self.streak>=25)&(s['height_gain']>.045),old_success)
        success=torch.where(stage==3,old_success&held,success)&~failed
        # Replace the old terminal bonus; one-finger success cannot be rewarded repeatedly.
        terminal_correction=40*(success.float()-old_success.float())-3*(timeout&old_success&~success&~failed).float()
        from .stage1_probe.logic import command_limit_cost
        raw_cost_correction=(command_limit_cost(raw_excess)-command_limit_cost(s['command_limit_excess']))*(stage>=2)
        r=r+terminal_correction-raw_cost_correction
        strength=torch.where(stage>=2,1.,torch.where(stage==1,.25,0.))
        extra=quality['reward']*safe*strength
        extra-=strength*.15*(s['speed']/.08-1).clamp_min(0).square().clamp_max(20)
        r+=extra
        info['wholehand']=quality['qualified'];info['thumb_distal_load']=quality['thumb_load'];info['four']=quality['four']
        for k in range(4):
            ids=stage==k
            if ids.any():
                for name,value in [('wholehand_reward',extra),('wholehand_terminal_correction',terminal_correction),('wholehand_raw_limit_correction',-raw_cost_correction),('wholehand_qualified',quality['qualified'].float())]:
                    v=value[ids];info['terms'][k][name]=torch.stack((v.sum(),v.square().sum(),v.new_tensor(len(v))))
        self.latest=dict(qualified=float(quality['qualified'][stage>=2].float().mean()) if (stage>=2).any() else 0.,
                         thumb_mean_N=quality['thumb_load'].mean(0).tolist())
        return r,success,failed,timeout,info
