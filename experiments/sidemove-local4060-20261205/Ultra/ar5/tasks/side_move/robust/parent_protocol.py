"""Retain the validated V3 recovery reset distribution and contact noise rule."""
import types
import torch


def contact_noise(stage,state,original):
    under=(state['bottom_load']/(.25*state['weight'][:,None])).clamp(0,1).amin(-1)
    side=(state['side_support_load']/(.02*state['weight'][:,None])).clamp(0,1).amin(-1)
    air=(state['clearance']/.035).clamp(0,1)*(1-state['platform_load']/state['weight']).clamp(0,1)
    return torch.where(stage==2,1-.7*under*side*air,original)


def install_parent_protocol(env,data):
    assert data['object_write_attempts']==0
    assert len(data['actual_insert'])==8192 and len(data['holding'])>=32
    for key in ['actual_insert','holding']:
        assert data[key].shape[1]==144 and torch.isfinite(data[key]).all()
    probabilities=torch.tensor(data['stage_probabilities'])
    env.banks.stage_probs=types.MethodType(lambda _:probabilities,env.banks)
    original_reset,original_noise=env.reset,env.noise_factor
    def reset(self,seed=None,ids=None,fixed_stage=None):
        ids=torch.arange(self.num_envs,device=self.device)if ids is None else ids
        original_reset(seed=seed,ids=ids,fixed_stage=fixed_stage)
        for stage,source in [(2,data['actual_insert']),(3,data['holding'])]:
            chosen=ids[self.stage[ids]==stage]
            if len(chosen):
                index=torch.randint(len(source),(len(chosen),),generator=self.banks.generator)
                self.restore(source[index],chosen,torch.full_like(chosen,stage),
                             torch.full_like(chosen,-4),index,torch.ones_like(chosen))
        return self.observation()
    def noise(self,state=None):
        state=self.state()if state is None else state
        return contact_noise(self.stage,state,original_noise(state))
    env.reset=types.MethodType(reset,env)
    env.noise_factor=types.MethodType(noise,env)
