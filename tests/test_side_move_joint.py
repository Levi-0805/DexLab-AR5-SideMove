import copy
import pytest
import torch
from ar5.tasks.side_move.joint.bank import ResetBank
from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO,gae
from ar5.tasks.side_move.joint.state import STATE_DIM, joint_permutation, pack, reorder_joints, unpack
from ar5.tasks.side_move.joint.evaluation import score


def test_lab_bank_permutates_measured_axes_without_changing_action_order():
    source = [f'joint_{i}' for i in range(46)]
    actual = source[::2] + source[1::2]
    values = torch.arange(2 * STATE_DIM).reshape(2, STATE_DIM)
    before = unpack(values)
    order = joint_permutation(source, actual)
    after = unpack(reorder_joints(values, order))
    assert torch.equal(after['q'], before['q'][:, order])
    assert torch.equal(after['qd'], before['qd'][:, order])
    for field in ('target', 'box', 'table', 'dr'):
        assert torch.equal(after[field], before[field])
    with pytest.raises(ValueError):
        joint_permutation(source, [*actual[:-1], 'other_joint'])


def banks(size=32):
    states=torch.zeros(4,size,STATE_DIM)
    for k in range(4):states[k,:,0]=100*k+torch.arange(size)
    groups=torch.zeros(4,size,dtype=torch.long);groups[1:,size//2:]=1
    return ResetBank(states,groups,seed=42)


def bundle_and_ppo():
    torch.set_num_threads(2)
    bundle=IndependentBundle(165,torch.zeros(4,26),torch.ones(4,26),torch.ones(4,26)*.05,42)
    cfg=dict(actor_lr=5e-5,critic_lr=3e-4,epochs=1,minibatch=32,target_kl=.025,clip=.2)
    return bundle,IndependentPPO(bundle,cfg)


def batch(bundle,stages):
    obs=torch.randn(len(stages),165)*.2
    obs[:,-4:]=torch.nn.functional.one_hot(torch.tensor(stages),4).float()
    factor=torch.ones(len(stages))
    action,lp,value,mean,sigma=bundle.act(obs,factor)
    advantage=torch.randn(len(stages))
    return dict(obs=obs,action=action,logp=lp,value=value,mean=mean,sigma=sigma,factor=factor,
                advantage=advantage,returns=value+advantage,raw_reward=torch.randn(len(stages))*.1)


def test_complete_state_round_trip_retains_velocities_targets_and_dr():
    x=torch.randn(11,STATE_DIM)
    assert STATE_DIM==144
    torch.testing.assert_close(pack(unpack(x)),x,rtol=0,atol=0)
    with pytest.raises(ValueError):unpack(x[:,:-1])


def test_actor_critic_and_optimizer_storage_are_private_per_stage():
    b,p=bundle_and_ppo();sets=[]
    for policy in b.policies:
        actor={v.data_ptr() for v in policy.actor.parameters()}
        critic={v.data_ptr() for v in policy.critic.parameters()}
        assert actor.isdisjoint(critic);sets.append(actor|critic|{policy.log_std.data_ptr()})
        assert policy.actor[0].in_features==165 and policy.critic[0].in_features==165
    assert all(sets[i].isdisjoint(sets[j]) for i in range(4) for j in range(i))
    assert len({id(v) for v in p.actor_opts+p.critic_opts})==8


def test_one_stage_update_leaves_other_weights_stats_and_optimizers_untouched():
    b,p=bundle_and_ppo();before=copy.deepcopy(b.state_dict())
    result=p.update(batch(b,[2]*64))
    assert set(result)=={2}
    for k in (0,1,3):
        prefix=f'policies.{k}.'
        for name,value in b.state_dict().items():
            if name.startswith(prefix):torch.testing.assert_close(value,before[name],rtol=0,atol=0)
        assert not p.actor_opts[k].state and not p.critic_opts[k].state
        assert p.samples[k]==0 and p.reward_second[k]==1
    assert p.actor_opts[2].state and p.critic_opts[2].state and p.samples[2]==64
    for name,value in b.policies[2].norm.state_dict().items():
        torch.testing.assert_close(value,before['policies.2.norm.'+name],rtol=0,atol=0)


def test_kl_stop_is_local_and_does_not_stop_another_actor_or_its_critic():
    b,p=bundle_and_ppo();data=batch(b,[0]*64+[1]*64)
    data['mean'][:64]+=10.
    before=copy.deepcopy(b.policies[0].actor.state_dict())
    result=p.update(data)
    assert result[0]['actor_early_stopped'] and result[0]['actor_steps']==0
    assert result[0]['critic_steps']>0 and result[1]['actor_steps']>0
    for name,value in b.policies[0].actor.state_dict().items():torch.testing.assert_close(value,before[name],rtol=0,atol=0)
    assert p.actor_opts[0].param_groups[0]['lr']<p.actor_opts[1].param_groups[0]['lr']
    assert p.actor_opts[2].param_groups[0]['lr']==5e-5


def test_rejected_actor_steps_restore_weights_and_adam_moments(monkeypatch):
    b,p=bundle_and_ppo();data=batch(b,[0]*64)
    before=copy.deepcopy(b.policies[0].actor.state_dict())
    original=p.actor_opts[0].step
    def overshoot(*args,**kwargs):
        result=original(*args,**kwargs)
        with torch.no_grad():b.policies[0].actor[-1].bias.add_(1.)
        return result
    monkeypatch.setattr(p.actor_opts[0],'step',overshoot)
    result=p.update(data)[0]
    assert result['actor_steps']==0 and result['actor_rollbacks']>=2 and result['critic_steps']>0
    assert not p.actor_opts[0].state
    assert p.actor_opts[0].param_groups[0]['lr']<=1e-5
    for name,value in b.policies[0].actor.state_dict().items():torch.testing.assert_close(value,before[name],rtol=0,atol=0)


def test_skill_boundary_preserves_terminal_income_and_blocks_successor_value():
    r=torch.tensor([[40.,1.],[2.,40.]])
    v=torch.tensor([[7.,3.],[100.,9.]])
    done=torch.tensor([[True,False],[False,True]])
    a,returns=gae(r,v,done,torch.tensor([500.,500.]))
    assert a[0,0]==33. and returns[0,0]==40.
    assert a[1,1]==31. and returns[1,1]==40.
    assert returns[1,0]>400.


def test_stage_sampling_is_uniform_then_inverse_success_with_a_floor():
    b=banks();torch.testing.assert_close(b.stage_probs(),torch.ones(4)*.25)
    b.stage_episodes[:]=200;b.stage_success[:]=torch.tensor([.9,.1,.5,.8])
    prob=b.stage_probs()
    assert prob[1]>prob[2]>prob[3]>prob[0] and (prob>=.1).all()
    torch.testing.assert_close(prob.sum(),torch.tensor(1.))


def test_group_balance_is_preserved_while_difficult_slots_get_more_draws():
    b=banks();b.success[0,1,:16]=0.;b.success[0,1,16:]=1.
    states,stage,source,index,group=b.sample(4096,1)
    assert .45<float((group==0).float().mean())<.55
    torch.testing.assert_close(states,b.seed[stage,index],rtol=0,atol=0)
    b=banks();b.groups[2]=1;b.success[0,2]=1.;b.success[0,2,0]=0.
    _,_,_,index,_=b.sample(4096,2)
    assert float((index==0).float().mean())>.15


def test_online_replacement_requires_downstream_real_handoff_competence_and_ramps():
    b=banks();original=b.seed.clone();b.insert(1,torch.ones(50,STATE_DIM))
    assert b.policy_count[1]==32 and b.policy_total[1]==50
    assert b._target_mix(1)==0.
    b.stage_wins[1]=32;b.stage_success[1]=.9;b.group_episodes[1,1]=64;b.group_success[1,1]=.1
    assert b._target_mix(1)==0.
    b.group_success[1,1]=.9
    assert b._target_mix(1)>0.
    b.record(torch.tensor([1]),torch.tensor([-1]),torch.tensor([0]),torch.tensor([True]),torch.tensor([1]))
    assert 0<float(b.mix_fraction[1])<=.00101
    torch.testing.assert_close(b.seed,original,rtol=0,atol=0)
    with pytest.raises(ValueError):b.insert(0,torch.ones(1,STATE_DIM))


def test_duplicate_slot_results_are_aggregated_and_chain_has_no_seed_slot():
    b=banks()
    b.record(torch.tensor([2,2,2]),torch.tensor([0,0,-1]),torch.tensor([7,7,0]),
             torch.tensor([True,False,True]),torch.tensor([1,1,1]))
    assert b.success[0,2,7]==.5 and b.visits[0,2,7]==2
    assert b.visits[0,2,0]==0 and b.stage_episodes[2]==3


def test_old_policy_slot_outcome_does_not_update_a_replacement_state():
    b=banks();b.insert(1,torch.ones(32,STATE_DIM));b.mix_fraction[1]=1.
    _,stage,source,ticket,group=b.sample(1,1)
    b.insert(1,torch.ones(32,STATE_DIM)*2.)
    b.record(stage,source,ticket,torch.tensor([False]),group)
    assert b.stage_episodes[1]==1
    assert b.visits[1,1].sum()==0


def test_checkpoint_restores_bank_draw_sequence_and_private_policy_outputs():
    b=banks();b.sample(100);state=copy.deepcopy(b.state_dict());expected=b.sample(100)
    c=banks();c.load_state_dict(state)
    for x,y in zip(c.sample(100),expected):torch.testing.assert_close(x,y,rtol=0,atol=0)
    bundle,_=bundle_and_ppo();data=batch(bundle,[0,1,2,3]*8)
    clone,_=bundle_and_ppo();clone.load_state_dict(bundle.state_dict())
    for x,y in zip(bundle.act(data['obs'],data['factor'],True),clone.act(data['obs'],data['factor'],True)):
        torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_best_checkpoint_prefers_actual_handoff_success_over_easy_seed_success():
    easy=dict(success_rate=.5,stages={1:dict(candidates=10,successes=5,groups={
        0:dict(candidates=5,successes=5),1:dict(candidates=5,successes=0)})})
    handoff=dict(success_rate=.4,stages={1:dict(candidates=10,successes=4,groups={
        0:dict(candidates=5,successes=2),1:dict(candidates=5,successes=2)})})
    assert score(handoff)>score(easy)
