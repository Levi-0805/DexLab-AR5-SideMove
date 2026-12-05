"""Explicit new experiment: keep Stage1-3 learners; initialize Stage4 anew."""
import hashlib
import torch


def digest(module):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes()
                                 for v in module.state_dict().values())).hexdigest()


def fork_three(bundle,ppo,bank,saved,scale):
    if saved['manifest']['recipe']!='sidemove-joint-lhtb-v1':
        raise ValueError('This migration accepts the original joint learner only')
    torch.testing.assert_close(torch.tensor(saved['manifest']['action_scale'][:3]),scale[:3].cpu(),rtol=0,atol=2e-6)
    fresh=digest(bundle.policies[3])
    for k in range(3):
        prefix=f'policies.{k}.'
        state={name[len(prefix):]:v for name,v in saved['model'].items() if name.startswith(prefix)}
        bundle.policies[k].load_state_dict(state)
        bundle.policies[k].noise_ceiling_factor=saved['ppo']['noise_ceiling'][k]
        ppo.actor_opts[k].load_state_dict(saved['ppo']['actor_optimizers'][k])
        ppo.critic_opts[k].load_state_dict(saved['ppo']['critic_optimizers'][k])
    for name in ('samples','actor_steps','critic_steps','reward_second'):
        getattr(ppo,name)[:3].copy_(saved['ppo'][name][:3])
    for name,current in bank.state_dict().items():
        if name in ('generator_state','capacity','warmup') or not torch.is_tensor(current):continue
        old=saved['bank'][name].cpu()
        if name in ('success','visits'):getattr(bank,name)[:,:3].copy_(old[:,:3])
        elif current.shape and current.shape[0]==4:getattr(bank,name)[:3].copy_(old[:3])
    assert digest(bundle.policies[3])==fresh
    assert not ppo.actor_opts[3].state and not ppo.critic_opts[3].state
    return dict(parent_iteration=saved['iteration'],parent_recipe=saved['manifest']['recipe'],
        transferred_stages=[1,2,3],fresh_actor_critic_stages=[4],stage4_action_bias='measured Stage3 terminal medoid',
        copied_probe_weights=False,imitation=False,stage4_initial_sha256=fresh,
        retained_stage_sha256=[digest(p) for p in bundle.policies[:3]])
