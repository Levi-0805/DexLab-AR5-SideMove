import json
import math
import torch
from ar5 import ROOT
from ar5.control import absolute_targets, gravity_feedforward
from ar5.curriculum import HoldingCurriculum
from ar5.tasks.contract import carry_gate, hold_requirement_steps, update_hold
from ar5.tasks.reward_shaping import hold_potential_delta
from ar5.ppo import ActorCritic, gae

def test_absolute_commands_do_not_accumulate_and_zero_means_zero():
    layout=json.loads((ROOT/'configs/SmallBoxHolding.json').read_text())
    scale=torch.tensor(layout['action_scale']); limits=torch.tensor([[-3.,3.]]*26)
    a=torch.randn(4,26)
    first=absolute_targets(a,scale,limits)
    for _ in range(100): assert torch.equal(absolute_targets(a,scale,limits),first)
    assert absolute_targets(torch.zeros_like(a),scale,limits).count_nonzero()==0
    # History and an unbounded raw target have no effect on a later command.
    absolute_targets(a*100,scale,limits)
    assert torch.equal(absolute_targets(a,scale,limits),first)

def test_hand_mimic_gravity_goes_to_driver_only():
    result=gravity_feedforward(torch.tensor([[2.,3.,5.]]),['a','b','c'],[0,1],
                              [dict(name='c',parent='b',mult=1.2)])
    torch.testing.assert_close(result,torch.tensor([[2.,9.,0.]]))

def test_hold_requires_150_unbroken_samples_and_all_physical_gates():
    required=hold_requirement_steps(3.,1/50)
    assert required==150
    h=torch.zeros(1,dtype=torch.long)
    for _ in range(149): h=update_hold(h,torch.tensor([True]))
    assert h.item()<required
    h=update_hold(h,torch.tensor([False]));assert h.item()==0
    for _ in range(150): h=update_hold(h,torch.tensor([True]))
    assert h.item()==required
    nominal=[torch.tensor([True])]+[torch.tensor([v]) for v in [.1,.01,.1,.02,.1,0.]]
    assert carry_gate(*nominal).item()
    for i,value in enumerate([False,.06,.04,.2,.09,.4,2.]):
        changed=nominal.copy();changed[i]=torch.tensor([value])
        assert not carry_gate(*changed).item()

def test_failed_hold_cycles_have_no_discounted_potential_income():
    gamma=.99**(.6); hold=[0,1,2,3,0,1,2,0];discounted=0.
    for t,(a,b) in enumerate(zip(hold,hold[1:])):
        discounted+=gamma**t*hold_potential_delta(torch.tensor([a]),torch.tensor([b]),150,gamma,torch.tensor([False])).item()
    assert abs(discounted)<1e-6

def test_gae_finite_horizon_does_not_bootstrap_reset_state():
    rewards=torch.tensor([[1.],[2.]])
    adv,returns=gae(rewards,torch.zeros_like(rewards),torch.tensor([[False],[True]]),torch.tensor([999.]),.9,1.)
    torch.testing.assert_close(returns,torch.tensor([[2.8],[2.]]))

def test_curriculum_deadlines_are_distinct_from_mastery():
    course=HoldingCurriculum()
    assert course.update(.90,.01) is None
    assert course.update(.90,.02)=='mastery';assert course.seconds==1.
    assert course.update(0.,.36)=='budget_deadline';assert course.seconds==2.
    assert course.update(0.,.51)=='budget_deadline';assert course.seconds==3.

def test_popart_preserves_raw_value_predictions_and_models_are_fresh():
    torch.set_num_threads(2)
    model=ActorCritic(torch.zeros(26),torch.full((26,),.05))
    optimizer=torch.optim.Adam(model.parameters())
    x=torch.randn(20,172)
    before=model.value(x).detach()
    model.update_value_scale(torch.randn(1000)*1000+2000,optimizer)
    torch.testing.assert_close(model.value(x),before,rtol=1e-4,atol=1e-4)
    assert model.distribution(torch.zeros(2,150)).mean.shape==(2,26)
    assert not optimizer.state

def test_50hz_retains_discount_and_gae_decay_per_second():
    assert math.isclose((.99**(.6))**50,.99**30)
    assert math.isclose((.95**(.6))**50,.95**30)
