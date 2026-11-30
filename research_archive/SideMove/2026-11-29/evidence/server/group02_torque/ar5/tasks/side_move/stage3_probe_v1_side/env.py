"""Original V1 dynamics, resets, observations and dense reward; corrected gate."""
import torch
from ar5.control import absolute_targets
from ..lift_probe.env import LiftEnv
from ..stage1_probe.scene import contact_points
from . import logic


class Stage3Env(LiftEnv):
    def __init__(self, stage=3, *args, **kwargs):
        if stage != 3:
            raise ValueError('This recipe must not change Stage4')
        super().__init__(stage,*args,**kwargs)

    def state(self):
        s=super().state()
        p,f=contact_points(self.scene['box_contact'],self.num_envs,self.physics_dt)
        local=torch.einsum('nfki,nij->nfkj',p-self.box.data.root_pos_w[:,None,None],s['R'])
        force=torch.einsum('nfki,nij->nfkj',f,s['R'])
        _,thumb=logic.side_contacts(local,force)
        s['thumb_side_load']=thumb
        s['side_support_load']=s['palm_load']+thumb
        return s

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
        ended=done.nonzero().flatten() if auto_reset else torch.empty(0,dtype=torch.long,device=self.device)
        for i in ended.tolist():
            self.completed.append(dict(success=bool(success[i]),failed=bool(failed[i]),timeout=bool(timeout[i]),
                length=int(self.age[i]),reward=float(self.episode_return[i]),max_progress=float(self.episode_max_progress[i]),
                clearance=float(s['clearance'][i]),dwell_steps=int(self.dwell[i]),
                palm_N=s['palm_load'][i].tolist(),thumb_side_N=s['thumb_side_load'][i].tolist(),
                side_support_N=s['side_support_load'][i].tolist(),bottom_N=s['bottom_load'][i].tolist()))
        if done.any() and auto_reset:
            self.reset(ids=ended)
            return self.observation(),reward,done,info
        return info['terminal_observation'],reward,done,info
