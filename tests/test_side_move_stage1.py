"""Critical task contracts; GPU/PhysX qualification is recorded separately."""
import torch
from ar5.tasks.side_move.stage1_probe.logic import (gates, reward, potential_difference, stage1_potential,
                                hand_geometry, control_costs, stage1_scores, progress_pose)
from ar5.tasks.side_move.stage1_probe.logic import command_limit_cost
from ar5.tasks.side_move.stage1_probe.ppo import ActorCritic, collect_rollout, gae


def nominal():
    scalar = lambda x:torch.tensor([x],dtype=torch.float32)
    return dict(body_force=scalar(0),arm_table_force=scalar(0),speed=scalar(.01),spin=scalar(.05),
        bottom_load=torch.tensor([[3.,3.]]),finger_count=torch.tensor([[2,2]]),weight=scalar(9.81),
        com_edge=scalar(.025),tilt=scalar(.05),center_height_error=scalar(0),x_error=scalar(0),
        yaw=scalar(0),left_gap=scalar(.03),roll=scalar(.06),platform_load=scalar(3.),
        support_x=torch.zeros(1,2),clearance=scalar(.1),goal_error=scalar(.01),
        palm_load=torch.tensor([[.5,.5]]),pos=torch.tensor([[.30,-.145,.6125]]),
        reach=torch.zeros(1,2),hand_orientation_error=torch.zeros(1,2),left_push=scalar(3.),
        joint_limit_cost=scalar(0),hand_table_force=torch.zeros(1,2))


def test_stage1_requires_actual_right_bottom_support_and_stability():
    s = nominal()
    assert gates(s)[0,0]
    for key,value in [('bottom_load',torch.tensor([[3.,0.]])),('speed',torch.tensor([.2])),
                      ('com_edge',torch.tensor([-.01])),('body_force',torch.tensor([10.]))]:
        changed = dict(s); changed[key] = value
        assert not gates(changed)[0,0]


def test_final_grip_does_not_accept_reference_palm_free_shortcut():
    s = nominal(); s['platform_load'] *= 0
    s['bottom_load'][:] = 4.
    assert gates(s)[0,2]
    s['palm_load'] *= 0
    assert not gates(s)[0,2]


def test_stage1_unguided_box_motion_loses_role_reward_and_reward_is_finite():
    s = nominal(); z = torch.zeros(1,26); flag = torch.tensor([False])
    _,loaded = reward(s,torch.tensor([.99]),z,z,flag,flag)
    s['bottom_load'][:,1] = 0
    result,unloaded = reward(s,torch.tensor([.99]),z,z,flag,flag)
    assert unloaded['object'] < loaded['object']
    assert torch.isfinite(result).all()


def test_v2_penalizes_the_observed_early_receiver_wedge():
    s = nominal(); s['pos'][:,1] = .165
    z = torch.zeros(1,26); flag = torch.tensor([False]); previous = torch.tensor([.035/.345])
    s['bottom_load'][:,1] = 2.
    supported,_ = reward(s,previous,z,z,flag,flag,version='v2')
    s['bottom_load'][:,1] = 6.
    wedged,_ = reward(s,previous,z,z,flag,flag,version='v2')
    assert wedged < supported


def test_v3_penalizes_measured_hand_table_loading_without_changing_success_gate():
    s = nominal(); z = torch.zeros(1,26); flag = torch.tensor([False])
    free,_ = reward(s,torch.tensor([1.]),z,z,flag,flag)
    s['hand_table_force'][:,0] = 10.8
    loaded,_ = reward(s,torch.tensor([1.]),z,z,flag,flag)
    assert loaded < free
    assert gates(s)[0,0]


def test_one_actor_outputs_all_26_absolute_commands_and_popart_preserves_value():
    torch.set_num_threads(2)
    model = ActorCritic(150,torch.ones(26),torch.ones(26)*.1)
    x = torch.randn(16,150); x[:,-3:] = torch.tensor([1.,0,0])
    assert model.distribution(x).mean.shape == (16,26)
    before = model.value(x).detach()
    opt = torch.optim.Adam(model.critic.parameters())
    model.popart(torch.randn(1000)*10+30,opt)
    torch.testing.assert_close(before,model.value(x),rtol=1e-4,atol=1e-5)


def test_exploration_refines_at_the_edge_without_changing_absolute_mean_or_onehot():
    model = ActorCritic(144,torch.zeros(26),torch.full((26,),.1))
    obs = torch.zeros(2,144); obs[:,-3] = 1.
    obs[:,118] = 2*.20
    obs[:,79] = torch.tensor([2*.20,2*(-.145)])
    before = obs.clone(); distribution = model.distribution(obs)
    torch.testing.assert_close(distribution.stddev[1]/distribution.stddev[0],torch.full((26,),.2))
    torch.testing.assert_close(distribution.mean,model.actor(obs))
    assert torch.equal(before,obs)


def test_potential_shaping_cannot_pay_a_discounted_forward_backward_cycle():
    phi = [0.,.2,.6,.3,0.]; total = 0.; gamma = .995
    for t,(a,b) in enumerate(zip(phi,phi[1:])):
        total += gamma**t*float(potential_difference(torch.tensor([a]),torch.tensor([b]),torch.tensor([False])))
    assert abs(total) < 1e-5
    torch.testing.assert_close(potential_difference(torch.tensor([.6]),torch.tensor([.9]),torch.tensor([True])),torch.tensor([-12.]))


def test_v4_does_not_reward_parking_halfway_through_the_push():
    s = nominal(); s['pos'][:,1] = .20-.345*.5; s['com_edge'][:] = -.12-s['pos'][:,1]
    s['speed'] *= 0; s['spin'] *= 0
    zero = torch.zeros(1,26); flag = torch.tensor([False])
    result,_ = reward(s,torch.tensor([.5]),zero,zero,flag,flag,version='v4',previous_potential=stage1_potential(s))
    assert result.item() < 0.


def v6_state(progress=.5):
    s = nominal()
    s.update(stage1_start_y=torch.tensor([.20]),stage1_span=torch.tensor([.345]),
             stage1_x_error=torch.tensor([0.]),contact_speed=torch.zeros(1,2),
             arm_levers=torch.full((2,7),.4),table_pos=torch.tensor([[.4525,.20,.45]]))
    s['pos'][:,1] = .20-.345*progress
    s['com_edge'] = -.12-s['pos'][:,1]
    s['speed'] *= 0; s['spin'] *= 0
    s['tilt'] *= 0
    return s


def test_hand_distances_follow_current_box_translation_and_rotation():
    box = torch.tensor([[.3,.2,.6125]])
    rotation = torch.eye(3)[None]
    palms = box[:,None]+torch.tensor([[[.04,.46,.17],[-.03,-.43,.09]]])
    palms_r = torch.diag_embed(torch.tensor([[[-1.,1.,-1.],[1.,-1.,-1.]]]))
    before = hand_geometry(box,rotation,palms,palms_r)
    angle = torch.tensor(.6); c,s = angle.cos(),angle.sin()
    transform = torch.tensor([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    offset = torch.tensor([.12,-.23,.04])
    after = hand_geometry(box@transform.T+offset,transform[None]@rotation,
        palms@transform.T+offset,transform[None,None]@palms_r)
    torch.testing.assert_close(after[0],before[0]@transform.T+offset)
    for a,b in zip(after[1:3],before[1:3]): torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(after[3],before[3],atol=5e-4,rtol=1e-5)
    # Moving only the object must immediately change the hand errors.
    moved = hand_geometry(box+torch.tensor([0.,-.10,0.]),rotation,palms,palms_r)
    assert not torch.allclose(moved[2],before[2])


def test_stage1_pose_and_progress_are_invariant_to_scene_dr_translation():
    s = v6_state(.6); changed = dict(s)
    offset = torch.tensor([[.008,-.007,.002]])
    changed.update(pos=s['pos']+offset,table_pos=s['table_pos']+offset,
                   stage1_start_y=s['stage1_start_y']+offset[:,1])
    for a,b in zip(progress_pose(s),progress_pose(changed)): torch.testing.assert_close(a,b)


def test_v6_does_not_punish_necessary_right_support_or_demand_continuous_left_push():
    s = v6_state(.5); z = torch.zeros(1,26); flag = torch.tensor([False])
    phi = stage1_potential(s,'v6')
    s['bottom_load'][:,1] = .5*s['weight']
    a,ta = reward(s,torch.tensor([.5]),z,z,flag,flag,'v6',phi)
    s['bottom_load'][:,1] = s['weight']
    b,tb = reward(s,torch.tensor([.5]),z,z,flag,flag,'v6',phi)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(ta['penalty'],tb['penalty'])
    s['left_push'] *= 0
    _,tc = reward(s,torch.tensor([.5]),z,z,flag,flag,'v6',phi)
    torch.testing.assert_close(tc['goal_cost'],tb['goal_cost'])
    torch.testing.assert_close(tc['object'],tb['object'])


def test_v6_goal_is_informative_at_the_observed_stall_without_early_braking():
    a,b,c = [v6_state(p) for p in (.60,.73,.85)]
    scores = [stage1_scores(s)[3].item() for s in (a,b,c)]
    assert scores[0] < scores[1] < scores[2]
    assert scores[1] > .5  # Old 30mm endpoint Gaussian was about 0.00008 here.
    moving = dict(b); moving['speed'] = torch.tensor([.20])
    torch.testing.assert_close(stage1_scores(b)[3],stage1_scores(moving)[3])
    z = torch.zeros(1,26); flag = torch.tensor([False])
    parked,terms = reward(b,torch.tensor([.73]),z,z,flag,flag,'v6',stage1_potential(b,'v6'))
    assert parked < 0 and terms['dense'] < 0


def test_control_cost_has_physical_deadbands_and_no_normal_motion_penalty():
    s = v6_state(); qd = torch.full((1,26),.3)
    s['contact_speed'][:] = .20
    delta = torch.zeros(1,26); delta[:,0] = .002
    v,a,_ = control_costs(s,delta,qd)
    assert v.item() == 0 and a.item() == 0
    s['contact_speed'][:] = .60
    v,a,_ = control_costs(s,delta*20,qd*10)
    assert 0 < v <= .001 and 0 < a <= .0005


def test_command_cost_uses_control_dt_and_arm_link_levers():
    s = v6_state(); delta = torch.zeros(1,26); delta[:,0] = .04
    qd = torch.zeros_like(delta)
    _,a,slew = control_costs(s,delta,qd,dt=.02)
    _,same,same_slew = control_costs(s,delta*2,qd,dt=.04)
    torch.testing.assert_close(a,same); torch.testing.assert_close(slew,same_slew)
    longer = dict(s); longer['arm_levers'] = s['arm_levers']*2
    _,b,_ = control_costs(longer,delta,qd)
    assert b > a


def test_v6_receiver_gets_guidance_to_unblock_before_the_box_can_move():
    s = v6_state(.73); rotation = torch.eye(3)[None]
    palms_r = torch.diag_embed(torch.tensor([[[-1.,1.,-1.],[1.,-1.,-1.]]]))
    palms = s['pos'][:,None]+torch.tensor([[[0.,.428,.155],[0.,-.333,.089]]])
    _,_,s['reach'],s['hand_orientation_error'] = hand_geometry(s['pos'],rotation,palms,palms_r)
    blocked = stage1_potential(s,'v6')
    palms[:,1,1] -= .010
    _,_,s['reach'],s['hand_orientation_error'] = hand_geometry(s['pos'],rotation,palms,palms_r)
    # A cooperative right-hand withdrawal is credited even before the left
    # hand can translate the blocked box; it does not require higher push force.
    assert stage1_potential(s,'v6') > blocked+.004


def test_production_collector_stores_neural_values_even_when_reward_logs_end_with_margin():
    class Model:
        def distribution(self, obs):
            return torch.distributions.Normal(torch.zeros(len(obs),26),torch.ones(len(obs),26)*.1)
        def value(self, obs): return 5.+obs[:,0]*.25
    class Env:
        def __init__(self): self.steps = 0
        def step(self, action):
            self.steps += 1
            obs = torch.full((2,4),float(self.steps))
            done = torch.tensor([False,self.steps==2])
            return obs,torch.full((2,),.1),done,dict(terms={
                'reward_component':torch.tensor([.02,.03]),
                'right_arm_margin_rad':torch.tensor([.001,.002])})
    model = Model()
    obs,tensors,info,terms = collect_rollout(Env(),model,torch.zeros(2,4),3)
    stored_obs,_,_,values,rewards,dones,_,_ = tensors
    torch.testing.assert_close(values,model.value(stored_obs.flatten(0,1)).reshape(3,2))
    assert values[0,0] == 5. and values[2,0] == 5.5
    advantage,_ = gae(rewards,values,dones,model.value(obs),.9,.8)
    torch.testing.assert_close(advantage[1,1],torch.tensor(.1-5.25))
    assert 'right_arm_margin_rad' in terms


def v7_state(progress=.3):
    s = v6_state(progress)
    s.update(command_limit_excess=torch.zeros(1,26),arm_margin_min=torch.full((1,2),.3),
             right_block=torch.tensor([0.]))
    return s


def r7(s, previous_potential=None):
    z = torch.zeros(1,26); flag = torch.tensor([False])
    return reward(s,torch.tensor([0.]),z,z,flag,flag,'v7',previous_potential)


def test_v7_has_full_path_goal_slope_and_penalizes_overshoot():
    scores = [r7(v7_state(p))[1]['pose_reward'].item() for p in (0.,.1,.2,.3,.5,.9,1.)]
    torch.testing.assert_close(torch.tensor(scores),torch.tensor([0.,.008,.016,.024,.040,.072,.080]),atol=1e-6,rtol=1e-5)
    s = v7_state(1.); before = r7(s)[1]['pose_reward']
    s['com_edge'] += .05
    assert r7(s)[1]['pose_reward'] < before


def test_v7_contact_reward_requires_real_load_and_cannot_be_replaced_by_proximity():
    s = v7_state(.3);s['left_push'] *= 0;s['bottom_load'][:,1] = 0
    free,terms = r7(s)
    assert terms['left_contact_reward'] == 0 and terms['right_contact_reward'] == 0
    # Palm distance/orientation are observed, but cannot generate R7 income.
    far = dict(s);far['reach'] = torch.full((1,2),.2);far['hand_orientation_error'] = torch.ones(1,2)
    torch.testing.assert_close(r7(far)[0],free)
    s['left_push'][:] = .20*s['weight'];s['bottom_load'][:,1] = .14*s['weight']
    loaded,terms = r7(s)
    assert loaded-free > .0349
    assert terms['left_contact_reward'] > .0149 and terms['right_contact_reward'] > .0199


def test_v7_has_no_potential_or_action_slew_dependency():
    s = v7_state(.3);a,_ = r7(s,torch.tensor([-100.]))
    z = torch.zeros(1,26); flag = torch.tensor([False])
    b,terms = reward(s,torch.tensor([1.]),z+100,z,flag,flag,'v7',torch.tensor([100.]))
    torch.testing.assert_close(a,b)
    assert terms['movement'] == 0 and terms['potential'] == 0


def test_v7_support_saturates_without_penalizing_necessary_large_load():
    s = v7_state(.5);s['bottom_load'][:,1] = .5*s['weight'];a,_ = r7(s)
    s['bottom_load'][:,1] = 1.*s['weight'];b,_ = r7(s)
    torch.testing.assert_close(a,b)


def test_raw_command_limit_cost_recovers_from_clamping_and_has_no_flat_tail():
    excess = torch.zeros(1,26);assert command_limit_cost(excess) == 0
    costs=[]
    for error in (.05,.10,.30):
        excess[:,18] = error;costs.append(command_limit_cost(excess).item())
    torch.testing.assert_close(torch.tensor(costs[:2]),torch.tensor([.001,.003]))
    assert costs[2] > costs[1] > costs[0]


def test_v7_does_not_pay_for_arm_assistance_and_fades_left_force_at_goal():
    s = v7_state(1.);_,terms = r7(s)
    assert terms['left_contact_reward'] < 1e-6
    s['body_force'][:] = 3.
    _,bad = r7(s)
    assert bad['dense'] == 0
