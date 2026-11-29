"""Opt-in motion shaping; no action filtering, physics changes, or new success gates."""
import types
import torch

DEFAULT=dict(version=1,ramp_updates=200,box_speed_mps=.15,contact_speed_mps=.20,
             spin_rps=.6,hand_force_weight_ratio=3.,box_cost=.08,contact_cost=.025,
             spin_cost=.015,force_cost=.015)


def excess(value,budget):
    x=(value.abs()/budget-1).clamp_min(0)
    return x.square()/(1+x.square())


def costs(state,hand_force,config):
    weight=state['weight'].clamp_min(.1)
    parts=dict(gentle_box=excess(state['speed'],config['box_speed_mps'])*config['box_cost'],
               gentle_contact=excess(state['contact_speed'],config['contact_speed_mps']).mean(-1)*config['contact_cost'],
               gentle_spin=excess(state['spin'],config['spin_rps'])*config['spin_cost'],
               gentle_force=excess(hand_force/weight[:,None],config['hand_force_weight_ratio']).mean(-1)*config['force_cost'])
    return sum(parts.values()),parts


def hand_forces(env):
    # Sum body-contact magnitudes per hand: sustained support below 3 weights is free.
    f=env.base.scene['box_contact'].data.force_matrix_w[:,0,:34]
    return f.norm(dim=-1).reshape(env.num_envs,2,17).sum(-1)


def install(env,config):
    if hasattr(env,'gentle_motion'):raise ValueError('Gentle wrapper installed twice')
    env.gentle_motion=dict(config);env.gentle_strength=0.;advance=env.advance
    def wrapped(self,actions):
        stages=self.stage.clone();reward,success,failed,timeout,info=advance(actions)
        penalty,parts=costs(info['state'],hand_forces(self),self.gentle_motion)
        strength=self.gentle_strength
        for k in range(4):
            mask=stages==k
            if not mask.any():continue
            for name,values in dict(parts,gentle_total=penalty).items():
                v=values[mask]*strength
                info['terms'][k][name]=torch.stack((v.sum(),v.square().sum(),v.new_tensor(len(v)))).detach()
        return reward-strength*penalty,success,failed,timeout,info
    env.advance=types.MethodType(wrapped,env)


class MotionMetrics:
    """Observed policy-motion statistics, scored alive candidates only; no simulator writes."""
    def __init__(self):self.rows={k:[] for k in range(4)}
    def observe(self,env,stages,alive,state):
        force=hand_forces(env).amax(-1)/state['weight'].clamp_min(.1)
        values=torch.stack((state['speed'],state['contact_speed'].amax(-1),state['spin'],force),-1).detach()
        for k in range(4):
            mask=alive&(stages==k)
            if mask.any():self.rows[k].append(values[mask].cpu())
    def report(self):
        names=['box_speed_mps','hand_contact_speed_mps','box_spin_rps','hand_force_weight_ratio'];out={}
        for k,rows in self.rows.items():
            if not rows:continue
            v=torch.cat(rows);out[str(k)]={'samples':len(v)}
            for j,name in enumerate(names):
                x=v[:,j];out[str(k)][name]=dict(mean=float(x.mean()),p95=float(x.quantile(.95)),max=float(x.max()))
        return dict(scope='All alive policy steps; phase-conditioned, not only successful trials; approach excluded',stages=out)
