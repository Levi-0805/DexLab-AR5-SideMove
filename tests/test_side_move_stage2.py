import torch
from ar5.tasks.side_move.stage2_probe import logic


def state():
    x = lambda n: torch.tensor([n],dtype=torch.float32)
    return dict(pos=torch.tensor([[.30,-.15,.608]]),left_gap=x(.04),roll=x(.13),tilt=x(.13),
        com_edge=x(.03),right_down=x(.045),bottom_load=torch.tensor([[2.,2.]]),
        finger_count=torch.tensor([[2,2]]),weight=x(9.81),platform_load=x(5.8),
        left_up_force=x(2.),insertion_depth=torch.tensor([[.025,.03]]),support_x=torch.zeros(1,2),
        speed=x(.01),spin=x(.05),x_error=x(0),yaw=x(0),body_force=x(0),arm_table_force=x(0),
        hand_table_force=torch.zeros(1,2),reach=torch.zeros(1,2),hand_orientation_error=torch.zeros(1,2),
        command_limit_excess=torch.zeros(1,26),contact_speed=torch.zeros(1,2),
        natural_open_history=torch.tensor([True]))


def test_natural_gap_precedes_left_loading_and_requires_actual_lowering():
    s=state();s['bottom_load'][:,0]=0;s['left_up_force']*=0
    assert logic.natural_open(s).all()
    s['left_up_force'][:]=3.
    assert not logic.natural_open(s).any()
    s['left_up_force']*=0;s['right_down']*=0
    assert not logic.natural_open(s).any()


def test_success_needs_route_history_actual_insertion_and_table_pivot():
    s=state();flag=torch.tensor([True]);assert logic.success_gate(s,flag).all()
    assert not logic.success_gate(s,~flag).any()
    for name,value in [('right_down',torch.tensor([0.])),('platform_load',torch.tensor([0.])),
                       ('finger_count',torch.tensor([[0,2]])),('bottom_load',torch.tensor([[0.,4.]]))]:
        changed=dict(s);changed[name]=value
        assert not logic.success_gate(changed,flag).any()


def test_palm_guidance_is_equivariant_to_current_box_translation_and_rotation():
    pos=torch.tensor([[.3,-.15,.61]])
    R=torch.eye(3)[None]
    palms=pos[:,None]+torch.tensor([[[0,.34,.0725],[0,-.34,.0725]]])
    hook=torch.diag_embed(torch.tensor([[[-1.,1,-1],[1,-1,-1]]]))
    reference=logic.geometry(pos,R,palms,hook)
    a=torch.tensor(.3);Q=torch.tensor([[a.cos(),-a.sin(),0],[a.sin(),a.cos(),0],[0,0,1.]])
    shift=torch.tensor([2.,-3.,1.])
    moved=logic.geometry(pos@Q.T+shift,Q[None],palms@Q.T+shift,Q[None,None]@hook)
    torch.testing.assert_close(moved[1],reference[1],atol=3e-7,rtol=0)
    torch.testing.assert_close(moved[0],reference[0]@Q.T+shift)


def test_reward_groups_are_bounded_and_left_jacking_cannot_earn_insertion_income():
    s=state();z=torch.zeros(1,26);flag=torch.tensor([False])
    result,terms=logic.reward(s,z,flag,flag)
    assert torch.isfinite(result).all()
    for name,upper in [('object',.04),('insertion',.04),('contact',.033),('stable',.03)]:
        assert 0 <= terms[name] <= upper+1e-7
    s['natural_open_history']=flag;s['right_down']*=0
    _,invalid=logic.reward(s,z,flag,flag)
    assert invalid['object']==0 and invalid['stable']==0
    assert 0 < invalid['insertion'] <= .0200001  # release guidance survives closed opening history
    assert invalid['contact']<=.0030001


def test_initial_bank_rejects_already_open_and_unsupported_states():
    s=state();s['left_gap'][:]=.003;s['roll']*=0;s['tilt']*=0;s['bottom_load'][:,0]=0
    assert logic.initial_gate(s).all()
    s['left_gap'][:]=.04;assert not logic.initial_gate(s).any()
    s['left_gap'][:]=.003;s['bottom_load']*=0;assert not logic.initial_gate(s).any()


def test_closed_gap_has_direct_lowering_and_side_release_guidance():
    s=state();s['natural_open_history'][:]=False;s['left_gap'][:]=0
    s['left_up_force']*=0;s['bottom_load'][:,0]=0;s['right_down']*=0
    z=torch.zeros(1,26);flag=torch.tensor([False])
    _,before=logic.reward(s,z,flag,flag)
    s['right_down'][:]=.010
    _,lowered=logic.reward(s,z,flag,flag)
    assert lowered['object'] > before['object']+.003
    assert before['insertion']>0 and before['contact']<=.0030001


def test_corridor_descends_outside_before_inward_insertion():
    pos=torch.zeros(1,3);R=torch.eye(3)[None]
    palms=torch.tensor([[[0.,.375,.120],[0.,-.350,.0725]]]);rot=R[:,None].expand(-1,2,-1,-1)
    closed=logic.geometry(pos,R,palms,rot,torch.tensor([0.]))[0]
    open_high=logic.geometry(pos,R,palms,rot,torch.tensor([.032]))[0]
    assert closed[0,0,2]==.120 and open_high[0,0,1]==.375
    assert open_high[0,0,2]<.08
    palms[0,0,2]=.075
    open_low=logic.geometry(pos,R,palms,rot,torch.tensor([.032]))[0]
    assert open_low[0,0,1]<.35
