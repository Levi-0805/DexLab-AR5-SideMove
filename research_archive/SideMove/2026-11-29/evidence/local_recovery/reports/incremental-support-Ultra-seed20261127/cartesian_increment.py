"""Continuous, branch-preserving PPO actions, using the existing joint servo.

Per arm: world linear velocity(3), angular velocity(3), nullspace rate(1),
then six hand joint rates. The policy, not an external teacher, owns actions.
"""
import types
import torch
from torch import nn
from torch.nn import functional as F


def install(env, stages=(2,3),tcp_offsets=None):
    env.cartesian_stages=tuple(stages)
    tool=torch.as_tensor(tcp_offsets,device=env.device,dtype=torch.float32) if tcp_offsets is not None else None
    original=env.advance
    def advance(self,actions):
        selected=torch.zeros_like(self.stage,dtype=torch.bool)
        for k in stages:selected|=self.stage==k
        ids=selected.nonzero().flatten();command=actions.clone()
        if len(ids):
            a=actions[ids].clamp(-1,1);qref=self.base.targets[ids].clone()
            if self.base.servo is not None:
                qref[:,:7]=self.base.servo.reference[ids,:7]
                qref[:,13:20]=self.base.servo.reference[ids,7:]
            measured=self.base.robot.data.joint_pos[ids][:,self.base.ids]
            target=qref.clone();eye=torch.eye(6,device=self.device)[None]
            for side,offset in enumerate((0,13)):
                sl=slice(offset,offset+7)
                ref=qref[:,sl].clamp(measured[:,sl]-.12,measured[:,sl]+.12)
                pose,J=self.base.arms[side].fk_jac(ref)
                if tool is not None:
                    radius=(pose[:,:3,:3]@tool[side,:,None]).squeeze(-1)
                    J=J.clone()
                    J[:,:3]+=torch.linalg.cross(J[:,3:].transpose(1,2),radius[:,None].expand(-1,7,-1),dim=-1).transpose(1,2)
                weighted=J.clone();weighted[:,3:]*=.2
                twist=torch.cat((a[:,offset:offset+3]*.05*.02,
                                 a[:,offset+3:offset+6]*1.0*.02*.2),-1)
                matrix=weighted@weighted.transpose(1,2)+1e-5*eye
                inverse=weighted.transpose(1,2)@torch.linalg.solve(matrix,eye.expand(len(ids),-1,-1))
                dq=(inverse@twist[...,None]).squeeze(-1)
                axis=torch.zeros(len(ids),7,device=self.device);axis[:,4]=1.
                null=axis-(inverse@weighted[:,:,4:5]).squeeze(-1)
                dq+=null*(a[:,offset+6]*.2*.02)[:,None]
                target[:,sl]=(ref+dq.clamp(-.03,.03)).clamp(measured[:,sl]-.12,measured[:,sl]+.12)
                hand=slice(offset+7,offset+13)
                target[:,hand]=qref[:,hand]+a[:,hand]*2.5*.02
            command[ids]=target/self.scale[self.stage[ids]]
        reward,success,failed,timeout,info=original(command)
        if len(ids):
            excess=(actions[ids].abs()-1.).clamp_min(0.).square().mean(-1)
            reward[ids]-=.002*excess
        return reward,success,failed,timeout,info
    env.advance=types.MethodType(advance,env)


def _basis(value,eps=.5):
    positive=torch.as_tensor(value)*eps;negative=-positive
    for _ in range(3):positive=F.elu(positive);negative=F.elu(negative)
    return float((positive-negative)/(2*eps))


@torch.no_grad()
def initialize(policy, stage):
    """Learnable geometric/contact prior encoded in ordinary MLP weights."""
    coefficients={};bias=torch.zeros(26,device=policy.log_std.device)
    def add(action,feature,gain):coefficients[action,feature]=coefficients.get((action,feature),0.)+gain
    if stage==1:
        for offset,feature in [(0,111),(13,114)]:
            for axis in (0,1):add(offset+axis,feature+axis,-1.2 if offset==0 else -.6)
        add(2,113,-1.2)
        add(15,142,.25);add(15,153,-.4)
        bias[15]=-.25*_basis(.9)+.4*_basis(.15)
    else:
        for offset,reach,bottom,palm,thumb,sign in [(0,111,152,154,159,1.),(13,114,153,155,160,-1.)]:
            add(offset,reach,-.6)
            position_gain=.12 if offset==0 else .04
            force_gain=.06 if offset==0 else .02
            add(offset+1,reach+1,-position_gain)
            add(offset+1,palm,sign*force_gain);add(offset+1,thumb,sign*force_gain)
            bias[offset+1]=-sign*force_gain*_basis(.03)
            add(offset+2,bottom,-.2);bias[offset+2]=.2*_basis(.4)
            if stage==2:
                add(offset+2,150,-.4);bias[offset+2]+=.4*_basis(.9)
            else:
                add(offset,120,5.);add(offset+1,121,5.);add(offset+2,122,5.)
    if stage!=3:
        # Align the two observable palm-frame axes with a downward hook.
        # This is encoded in trainable weights; joint IK remains continuous.
        for offset,base,gx,gy in [(0,99,-1.,1.),(13,105,1.,-1.)]:
            add(offset+3,base+5,-.25*gy)
            add(offset+4,base+4,.25*gx)
            add(offset+5,base+2,-.25*gx);add(offset+5,base+1,.25*gy)
        add(6,4,-.157);add(19,17,-.157)
    features=sorted({feature for action,feature in coefficients});reserved=2*len(features)
    linear=[m for m in policy.actor if isinstance(m,nn.Linear)]
    assert len(linear)==4 and reserved<min(linear[0].out_features,linear[1].out_features,linear[2].out_features)
    first,middle,last_hidden,head=linear
    first.weight[:reserved]=0.;first.bias[:reserved]=0.
    for layer in (middle,last_hidden):
        layer.weight[:reserved]=0.;layer.weight[:,:reserved]=0.;layer.bias[:reserved]=0.
        for i in range(reserved):layer.weight[i,i]=1.
    head.weight.zero_();head.bias.copy_(bias)
    for i,feature in enumerate(features):
        first.weight[2*i,feature]=.5;first.weight[2*i+1,feature]=-.5
        policy.norm.mean[feature]=0.;policy.norm.var[feature]=1.
        for action in range(26):
            gain=coefficients.get((action,feature),0.)
            head.weight[action,2*i]=gain;head.weight[action,2*i+1]=-gain
    sigma=.01 if stage==3 else .10
    policy.initial_std.fill_(sigma);policy.log_std.fill_(torch.log(torch.tensor(sigma)).item())
    if stage!=3:
        for sl in (slice(3,6),slice(16,19)):policy.initial_std[sl]=.25;policy.log_std[sl]=torch.log(torch.tensor(.25))
        for sl in (slice(7,13),slice(20,26)):policy.initial_std[sl]=.15;policy.log_std[sl]=torch.log(torch.tensor(.15))
    return dict(stage=stage,features=features,initial_std=sigma,learnable_prior=True)
