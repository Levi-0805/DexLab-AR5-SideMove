"""Preserve each private BBC's observation semantics and physical action units."""
import hashlib
from pathlib import Path
import torch
from ..joint.ppo import IndependentBundle
from ..stage1_probe import logic as s1
from ..stage2_probe import logic as s2
from ..lift_probe import logic as lift


def views(env, state=None):
    """Candidate views share certified physical references, never switch-reset them.

    Off-phase dwell is zero. Geometry, target and clock denominator belong to
    the candidate BBC. The view for the certified phase is the native input.
    """
    s=env.state() if state is None else state
    obs=env.observation(s);result=obs[:,None,:].repeat(1,4,1)
    geos=[s1.hand_geometry(s['pos'],s['R'],s['palms'],s['palm_R']),
          s2.geometry(s['pos'],s['R'],s['palms'],s['palm_R'],s['left_gap']),
          lift.geometry(s['pos'],s['R'],s['palms'],s['palm_R'])]
    goal1=torch.stack((s['table_pos'][:,0]-.1525,s['edge']-.025,s['height']+.0625),-1)
    goal2=goal1.clone();goal2[:,1]=s['edge']-.075
    goal2[:,2]=s['height']+.0625*torch.cos(s['roll'])-s['com_edge']*torch.sin(s['roll'])
    goal3=env.start_pos.clone();goal3[:,2]=s['height']+.180
    goals=[goal1,goal2,goal3,env.start_pos]
    for k in range(4):
        result[:,k,111:117]=5*geos[min(k,2)][1].flatten(1)
        result[:,k,120:123]=2*(goals[k]-s['pos'])
        result[:,k,137]=env.base.age/env.max_steps[k]
        result[:,k,138]=torch.where(env.stage==k,env.base.dwell/env.dwell_required[k],0.)
        result[:,k,161:165]=torch.nn.functional.one_hot(torch.full_like(env.stage,k),4)
    return result.clamp(-10,10)


class FrozenBBC:
    def __init__(self,env,path):
        self.sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.bundle=IndependentBundle(165,env.ready,env.scale,env.initial_std).to(env.device)
        c=torch.load(path,map_location=env.device,weights_only=False)
        if c['recipe']!='sidemove-bbc-v1' or not c['frozen_for_tsc']:raise ValueError('A frozen BBC export is required')
        torch.testing.assert_close(env.scale,env.scale.new_tensor(c['manifest']['action_scale']),rtol=0,atol=1e-6)
        self.bundle.load_state_dict(c['model']);self.bundle.eval().requires_grad_(False)
        self.scale=env.scale;self.limits=env.base.limits

    @torch.no_grad()
    def targets(self,env,skill,state=None):
        obs=views(env,state);q=obs.new_empty(len(obs),26)
        for k,p in enumerate(self.bundle.policies):
            ids=skill==k
            if ids.any():q[ids]=p.actor(p.norm(obs[ids,k]))*self.scale[k]
        return q.clamp(self.limits[:,0],self.limits[:,1])

    def fingerprint(self):
        h=hashlib.sha256()
        for key,value in self.bundle.state_dict().items():
            h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
