import torch
from ar5.tasks.side_move.lift_probe import logic
from ar5.tasks.side_move.lift_probe.ppo import ActorCritic


def state():
    f=lambda x:torch.tensor([x],dtype=torch.float32)
    return dict(pos=torch.tensor([[.30,-.17,.73]]),clearance=f(.08),platform_load=f(0),
        weight=f(9.81),bottom_load=torch.tensor([[4.,4.5]]),finger_count=torch.tensor([[1,2]]),
        palm_load=torch.tensor([[.5,.6]]),body_force=f(0),arm_table_force=f(0),hand_table_force=torch.zeros(1,2),
        xy_drift=f(.07),height_error=f(.06),tilt=f(.20),yaw_error=f(.25),speed=f(.02),spin=f(.1),
        reach=torch.zeros(1,2),command_limit_excess=torch.zeros(1,26),contact_speed=torch.zeros(1,2),
        height=f(.55),com_edge=f(.05),left_gap=f(.03))


def test_lift_accepts_broad_pose_and_partial_finger_support_with_real_palms():
    s=state();assert logic.success_gate(s,3).all()
    for key,value in [('palm_load',torch.tensor([[0.,2.]])),('bottom_load',torch.tensor([[0.,9.]])),
                      ('finger_count',torch.tensor([[0,4]])),('platform_load',torch.tensor([5.])),
                      ('clearance',torch.tensor([-.01]))]:
        changed=dict(s);changed[key]=value
        assert not logic.success_gate(changed,3).any()


def test_fixed_hold_contract_has_no_curriculum():
    assert logic.HOLD_SECONDS=={3:.5,4:3.}
    assert round(logic.HOLD_SECONDS[3]/.02)==25
    assert round(logic.HOLD_SECONDS[4]/.02)==150


def test_lifting_reward_improves_before_airborne_and_has_no_overload_penalty():
    s=state();z=torch.zeros(1,26);flag=torch.tensor([False])
    s['clearance'][:]=-.04;s['platform_load'][:]=6.
    _,low=logic.reward(s,z,flag,flag,3)
    s['clearance'][:]=-.02;s['platform_load'][:]=5.
    _,raised=logic.reward(s,z,flag,flag,3)
    assert raised['object']>low['object']>0
    s['bottom_load'][:]=torch.tensor([1.5,8.]);r,_=logic.reward(s,z,flag,flag,3)
    assert torch.isfinite(r).all()


def test_grasp_targets_follow_current_box_frame():
    pos=torch.tensor([[.3,-.2,.72]]);R=torch.eye(3)[None]
    palms=pos[:,None]+torch.tensor([[[0.,.34,.075],[0.,-.34,.075]]]);rot=R[:,None].expand(-1,2,-1,-1)
    a=logic.geometry(pos,R,palms,rot)
    angle=torch.tensor(.4);Q=torch.tensor([[angle.cos(),-angle.sin(),0],[angle.sin(),angle.cos(),0],[0,0,1.]])
    shift=torch.tensor([4.,-2.,1.])
    b=logic.geometry(pos@Q.T+shift,Q[None],palms@Q.T+shift,Q[None,None]@rot)
    torch.testing.assert_close(a[1],b[1],atol=4e-7,rtol=0)
    torch.testing.assert_close(a[0]@Q.T+shift,b[0])


def test_four_stage_actor_and_critic_observe_the_hold_label():
    model=ActorCritic(157,torch.zeros(26),torch.ones(26)*.03)
    obs=torch.zeros(4,157);obs[:,-4:]=torch.eye(4)
    with torch.no_grad():
        model.log_std[3].add_(.1)
        distribution=model.distribution(obs)
    assert distribution.mean.shape==(4,26) and model.value(obs).shape==(4,)
    assert (distribution.stddev[3]>distribution.stddev[2]).all()
    assert model.actor[0].in_features==157 and model.critic[0].in_features==157


def test_floor_clamping_and_side_only_grasps_cannot_qualify():
    s=state();s['bottom_load']*=0;s['palm_load'][:]=10.
    assert not logic.success_gate(s,3).any()
    s=state();s['height_error'][:]=0;s['platform_load'][:]=1.
    assert not logic.success_gate(s,4).any()
    s['clearance'][:]=0;s['platform_load'][:]=s['weight']
    _,terms=logic.reward(s,torch.zeros(1,26),torch.tensor([False]),torch.tensor([False]),4)
    assert terms['object']==0 and terms['stable']==0


def test_airborne_reset_is_not_a_full_palm_success():
    s=state();s['palm_load']*=0
    assert logic.initial_gate(s,4).all() and logic.motion_gate(s,4).all()
    assert not logic.success_gate(s,4).any()


def test_thumb_clearance_signal_fades_only_after_actual_palm_contact():
    s=state();s['palm_load']*=0;s['thumb_wall']=torch.ones(1,2)*10
    flag=torch.tensor([False]);z=torch.zeros(1,26)
    _,blocked=logic.reward(s,z,flag,flag,3)
    s['palm_load'][:]=1.
    _,loaded=logic.reward(s,z,flag,flag,3)
    assert blocked['thumb_clearance']<0 and loaded['thumb_clearance']==0
