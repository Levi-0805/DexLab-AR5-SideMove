import torch
from ar5.tasks.side_move.fourfinger_training import ResidualBundle, finger_reward
from ar5.tasks.side_move.hand_synergy import support_quality,coordinated_basis,decode
from ar5.tasks.side_move.joint.ppo import IndependentPPO


def test_single_finger_cannot_beat_distributed_support():
    loads=torch.tensor([[[4.,0,0,0],[1.,1,1,1]],[[1.,1,1,1],[1.,1,1,1]]])
    weight=torch.ones(2)*9.81
    assert finger_reward(loads,weight)[1]>finger_reward(loads,weight)[0]
    assert support_quality(loads,weight)['qualified'].all(-1).tolist()==[False,True]


def test_two_axis_rate_limiter_remains_in_plane():
    b=coordinated_basis();mean=torch.tensor([.57,.57,.57,.49])
    previous=mean+torch.tensor([[.02,-.04]])@b.T
    target=decode(torch.tensor([[.08,.08]]),mean,b,torch.zeros(4),torch.ones(4))
    delta=target-previous
    limited=previous+delta*(.008/delta.abs().amax(-1)).clamp_max(1)[:,None]
    assert (limited-previous).abs().max()<=.008001
    residual=limited-mean
    torch.testing.assert_close(residual@b@b.T,residual)


def test_reduced_actions_logprob_and_real_ppo_update():
    torch.set_num_threads(2);torch.manual_seed(9)
    model=ResidualBundle(192,'cpu')
    obs=torch.randn(64,192);obs[:,-4:]=0;obs[:32,-2]=1;obs[32:,-1]=1
    factor=torch.ones(64)
    action,lp,value,mean,sigma=model.act(obs,factor)
    assert action.shape==(64,22)
    for k in (2,3):
        ids=obs[:,-4:].argmax(-1)==k
        torch.testing.assert_close(lp[ids],model.policies[k].distribution(obs[ids],factor[ids]).log_prob(action[ids]).sum(-1))
    cfg=dict(actor_lr=3e-5,critic_lr=3e-4,epochs=1,minibatch=32,target_kl=.02,clip=.2)
    ppo=IndependentPPO(model,cfg)
    batch=dict(obs=obs,action=action,logp=lp,value=value,mean=mean,sigma=sigma,factor=factor,
               advantage=torch.randn(64),returns=value+torch.randn(64),raw_reward=torch.ones(64)*.1)
    stats=ppo.update(batch)
    assert set(stats)=={2,3}
    assert all(s['actor_steps']>0 and s['critic_steps']>0 for s in stats.values())
    copy=ResidualBundle(192,'cpu');copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy.act(obs,factor,True)[0],model.act(obs,factor,True)[0])
