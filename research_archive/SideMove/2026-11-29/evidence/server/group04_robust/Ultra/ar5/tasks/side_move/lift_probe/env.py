"""Shared, independently reset Stage3/4 environments with absolute joint actions."""
import json
import torch
from ar5 import ROOT
from ar5.control import absolute_targets
from ..stage1_probe.env import Stage1Env
from ..stage1_probe.scene import JOINTS
from . import logic


class LiftEnv(Stage1Env):
    def __init__(self,stage=3,num_envs=256,device='cuda:0',seed=20261111,bank=None,
                 episode_seconds=8.,dr=True,arm_noise_mm=None):
        if stage not in (3,4):raise ValueError('Lift probe stage must be 3 or 4')
        self.stage=stage
        self.fixtures=json.loads((ROOT/f'configs/SideMoveStage{stage}Seeds.json').read_text())['fixtures']
        self.start_pos=torch.zeros(num_envs,3,device=device)
        self.goal_pos=torch.zeros_like(self.start_pos)
        self.start_yaw=torch.zeros(num_envs,device=device)
        self.dwell_steps=round(logic.HOLD_SECONDS[stage]/.02)
        noise=(20. if stage==3 else 8.) if arm_noise_mm is None else arm_noise_mm
        super().__init__(num_envs,device,seed,bank,episode_seconds,dr,'v7',noise)

    def calibrate_actions(self):
        self.ready=torch.tensor(self.fixtures[0]['target'],device=self.device)
        scale,std,levers=super().calibrate_actions()
        for i in (0,13):
            hand=std.new_tensor([.020,.060,.060,.060,.060,.060] if self.stage==3 else [.012,.040,.035,.035,.035,.035])
            std[i+7:i+13]=hand/scale[i+7:i+13]
        return scale,std.clamp_min(1e-4),levers

    def nominal_states(self,n):
        f=self.fixtures[0]
        ordered=[f['joint_names'].index(name) for name in self.robot.joint_names]
        q=torch.tensor(f['q'])[:,None].T.repeat(n,1)[:,ordered]
        return dict(q=q,qd=torch.zeros_like(q),target=torch.tensor(f['target']).repeat(n,1),
            box=torch.tensor(f['box']).repeat(n,1),table=torch.tensor(f['table']).repeat(n,1),dr=torch.tensor(f['dr']).repeat(n,1))

    def make_seeds(self,size=8192,seed=None):
        s={k:v.to(self.device) for k,v in self.nominal_states(size).items()}
        s['box'][:,7:]=0.
        if not self.dr_enabled:return {k:v.cpu() for k,v in s.items()}
        g=torch.Generator(device=self.device).manual_seed(self.seed if seed is None else seed)
        def rnd(*shape):return torch.rand(*shape,device=self.device,generator=g)
        offset=(rnd(size,3)-.5)*s['box'].new_tensor([.010,.010,.004])
        s['box'][:,:3]+=offset;s['table'][:,:3]+=offset
        joint_delta=torch.zeros_like(s['q'])
        for i,kin in enumerate(self.arms):
            sl=slice(i*13,i*13+7);T,_=kin.fk_jac(s['target'][:,sl])
            solved,error=kin.solve(s['target'][:,sl],T[:,:3,3]+offset,T[:,:3,:3],iterations=12)
            if error.max()>.001:raise RuntimeError('Lift/hold reset IK residual exceeds 1 mm')
            s['q'][:,self.ids[i*13:i*13+7]]+=solved-s['target'][:,sl]
            s['target'][:,sl]=solved
            hand=slice(i*13+7,i*13+13);jitter=(rnd(size,6)-.5)*.008
            s['target'][:,hand]+=jitter;s['q'][:,self.ids[i*13+7:i*13+13]]+=jitter
            joint_delta[:,self.ids[i*13+7:i*13+13]]=jitter
        for m in JOINTS['mimic_joints']:
            j=self.robot.joint_names.index(m['name']);p=self.robot.joint_names.index(m['parent'])
            # Retain the measured follower deflection of loaded grasps.
            joint_delta[:,j]=joint_delta[:,p]*m['mult']
            s['q'][:,j]+=joint_delta[:,j]
        s['dr']=torch.stack((.90+.20*rnd(size),.30+.14*rnd(size),.95+.10*rnd(size),.95+.10*rnd(size),
                             .32+.06*rnd(size),.27+.06*rnd(size)),-1)
        return {k:v.cpu() for k,v in s.items()}

    def set_reference(self,ids=None):
        ids=torch.arange(self.num_envs,device=self.device) if ids is None else ids
        s=super().state()
        self.start_pos[ids]=s['pos'][ids];self.goal_pos[ids]=s['pos'][ids]
        self.start_yaw[ids]=s['yaw'][ids]
        if self.stage==3:self.goal_pos[ids,2]=s['height'][ids]+.180

    def reset(self,seed=None,ids=None):
        super().reset(seed,ids);self.set_reference(ids)
        return self.observation()

    def state(self):
        s=super().state()
        desired,error,reach,angle,gap=logic.geometry(s['pos'],s['R'],s['palms'],s['palm_R'])
        yaw_error=torch.atan2(torch.sin(s['yaw']-self.start_yaw),torch.cos(s['yaw']-self.start_yaw))
        s.update(desired_palms=desired,reach_vector=error,reach=reach,hand_orientation_error=angle,
            palm_gap=gap,xy_drift=(s['pos'][:,:2]-self.start_pos[:,:2]).norm(dim=-1),
            height_error=s['pos'][:,2]-self.goal_pos[:,2],yaw_error=yaw_error,stage1_goal=self.goal_pos)
        force=self.scene['box_contact'].data.force_matrix_w[:,0]
        local=torch.einsum('nfi,nij->nfj',force,s['R'])
        thumbs=[]
        for i,sign in enumerate((1,-1)):
            raw=force[:,i*17+1:i*17+5];normal=(-sign*local[:,i*17+1:i*17+5,1]).clamp_min(0.)
            thumbs.append(torch.where(normal>.5*raw.norm(dim=-1),normal,0.).sum(-1))
        s['thumb_wall']=torch.stack(thumbs,-1)
        return s

    def observation(self,state=None):
        s=self.state() if state is None else state
        base=super().observation(s)[:,:-3].clone()
        base[:,138]=self.dwell/self.dwell_steps
        extra=torch.cat((2*self.start_pos,(s['clearance']/.10)[:,None],
                         (s['platform_load']/s['weight'])[:,None],s['bottom_load']/s['weight'][:,None],
                         s['palm_load']/s['weight'][:,None],s['palm_gap']/.03,(s['yaw_error']/.5)[:,None]),-1)
        onehot=base.new_zeros(self.num_envs,4);onehot[:,self.stage-1]=1.
        return torch.cat((base,extra,onehot),-1).clamp(-10,10)

    def step(self,actions,auto_reset=True):
        self.targets=absolute_targets(actions,self.scale,self.limits);self.actions=actions.clone()
        self.physics();self.age+=1;s=self.state()
        s['command_limit_excess']=(actions*self.scale-self.targets).abs()
        gate=logic.success_gate(s,self.stage);self.dwell=torch.where(gate,self.dwell+1,0)
        success=self.dwell>=self.dwell_steps
        finite=torch.isfinite(self.robot.data.joint_pos).all(-1)
        failed=logic.failure(s,finite);timeout=self.age>=self.max_steps
        done=success|failed|timeout
        reward,terms=logic.reward(s,self.robot.data.joint_vel[:,self.ids],success,failed|(timeout&~success),self.stage)
        self.progress=terms['progress'];self.episode_return+=reward
        self.episode_max_progress=torch.maximum(self.episode_max_progress,self.progress)
        self.last_state,self.last_terms=s,terms
        info=dict(success=success.clone(),failed=failed.clone(),timeout=timeout.clone(),state=s,terms=terms,
                  terminal_observation=self.observation(s))
        ended=done.nonzero().flatten()
        for i in ended.tolist():
            self.completed.append(dict(success=bool(success[i]),failed=bool(failed[i]),timeout=bool(timeout[i]),
                length=int(self.age[i]),reward=float(self.episode_return[i]),max_progress=float(self.episode_max_progress[i]),
                clearance=float(s['clearance'][i]),dwell_steps=int(self.dwell[i]),
                palm_N=s['palm_load'][i].tolist(),bottom_N=s['bottom_load'][i].tolist()))
        if len(ended) and auto_reset:
            self.reset(ids=ended);return self.observation(),reward,done,info
        return info['terminal_observation'],reward,done,info
