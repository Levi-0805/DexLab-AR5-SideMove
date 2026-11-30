import torch
from ar5.tasks.side_move.robust.gentle import DEFAULT,costs,install
from types import SimpleNamespace

def state(speed=0.,contact=0.,spin=0.):
    return dict(speed=torch.tensor([speed]),contact_speed=torch.tensor([[contact,contact]]),spin=torch.tensor([spin]),weight=torch.tensor([10.]))

def test_support_and_slow_movement_are_not_penalized():
    c,_=costs(state(.15,.2,.6),torch.tensor([[10.,20.]]),DEFAULT)
    assert c.item()==0

def test_fast_motion_and_impacts_cost_more_without_rewarding_inactivity():
    base,_=costs(state(),torch.zeros(1,2),DEFAULT)
    fast,_=costs(state(1.,1.,2.),torch.tensor([[100.,100.]]),DEFAULT)
    medium,_=costs(state(.3,.4,1.),torch.tensor([[40.,40.]]),DEFAULT)
    assert 0==base<medium<fast<.135

def test_reward_wrapper_preserves_actions_outcomes_and_state():
    actions=torch.ones(1,26);success=torch.tensor([True]);failed=torch.tensor([False]);timeout=failed.clone();s=state(1.,1.,1.)
    def advance(a):
        assert a is actions
        return torch.tensor([40.]),success,failed,timeout,dict(state=s,terms={0:{}})
    force=torch.zeros(1,1,52,3)
    env=SimpleNamespace(stage=torch.tensor([0]),num_envs=1,advance=advance,base=SimpleNamespace(scene={'box_contact':SimpleNamespace(data=SimpleNamespace(force_matrix_w=force))}))
    install(env,dict(DEFAULT));r,*rest=env.advance(actions);assert r.item()==40. and rest[0] is success and rest[-1]['state'] is s
    env.gentle_strength=1.;r,*rest=env.advance(actions);assert 39.8<r.item()<40. and rest[0] is success and rest[1] is failed and rest[2] is timeout


def test_motion_statistics_exclude_dead_candidates_and_preserve_stage_counts():
    from ar5.tasks.side_move.robust.gentle import MotionMetrics
    f=torch.zeros(3,1,52,3)
    env=SimpleNamespace(num_envs=3,base=SimpleNamespace(scene={'box_contact':SimpleNamespace(data=SimpleNamespace(force_matrix_w=f))}))
    s=dict(speed=torch.tensor([.1,100.,.2]),contact_speed=torch.ones(3,2)*.1,spin=torch.zeros(3),weight=torch.ones(3)*10.)
    m=MotionMetrics();m.observe(env,torch.tensor([0,0,2]),torch.tensor([True,False,True]),s)
    report=m.report()['stages'];assert report['0']['samples']==1 and report['2']['samples']==1
    assert abs(report['0']['box_speed_mps']['max']-.1)<1e-6


def test_push_slew_only_changes_pushing_arm_in_stage_zero():
    from ar5.tasks.side_move.robust.gentle import limit_push_command
    actions=torch.ones(4,26);stages=torch.arange(4);targets=torch.zeros(4,26);scale=torch.ones(4,26);limits=torch.tensor([[-2.,2.]]*26)
    result=limit_push_command(actions,stages,targets,scale,limits,list(range(7)),.5)
    assert torch.allclose(result[0,:7],torch.full((7,),.01))
    assert torch.equal(result[1:],actions[1:]) and torch.equal(result[0,7:],actions[0,7:])
    assert torch.equal(actions,torch.ones(4,26))
    small=actions*.001
    assert torch.equal(limit_push_command(small,stages,targets,scale,limits,list(range(7)),.5),small)


def test_v2_keeps_a_strong_high_speed_penalty_slope():
    from ar5.tasks.side_move.robust.gentle import PUSH_ONLY_DEFAULT
    a,_=costs(state(1.),torch.zeros(1,2),PUSH_ONLY_DEFAULT)
    b,_=costs(state(1.1),torch.zeros(1,2),PUSH_ONLY_DEFAULT)
    assert b-a>.07


def test_v2_has_no_added_penalty_in_insert_lift_hold():
    from ar5.tasks.side_move.robust.gentle import PUSH_ONLY_DEFAULT
    n=4;s={k:v.repeat(n,*([1]*(v.ndim-1)))for k,v in state(1.,1.,1.).items()}
    def advance(a):return torch.ones(n),torch.zeros(n,dtype=torch.bool),torch.zeros(n,dtype=torch.bool),torch.zeros(n,dtype=torch.bool),dict(state=s,terms={k:{}for k in range(4)})
    f=torch.zeros(n,1,52,3);env=SimpleNamespace(stage=torch.arange(n),num_envs=n,advance=advance,base=SimpleNamespace(scene={'box_contact':SimpleNamespace(data=SimpleNamespace(force_matrix_w=f))}))
    install(env,dict(PUSH_ONLY_DEFAULT));env.gentle_strength=1
    reward,*rest=env.advance(torch.ones(n,26))
    assert reward[0]<1 and torch.equal(reward[1:],torch.ones(3))


def test_push_filter_does_not_hide_raw_command_limit_penalty():
    from ar5.tasks.side_move.robust.gentle import PUSH_ONLY_DEFAULT
    from ar5.tasks.side_move.stage1_probe.logic import command_limit_cost
    limits=torch.tensor([[-1.,1.]]*26);scale=torch.ones(4,26)
    sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros(1,1,52,3)))
    b=SimpleNamespace(targets=torch.zeros(1,26),limits=limits,arm_columns=list(range(7))+list(range(13,20)),scene={'box_contact':sensor})
    def advance(a):
        s=state();s['command_limit_excess']=(a-a.clamp(-1,1)).abs()
        return torch.ones(1)-command_limit_cost(s['command_limit_excess']),torch.tensor([False]),torch.tensor([False]),torch.tensor([False]),dict(state=s,terms={0:{}})
    env=SimpleNamespace(stage=torch.tensor([0]),num_envs=1,scale=scale,base=b,advance=advance)
    install(env,dict(PUSH_ONLY_DEFAULT,push_slew_rad_s=.5));a=torch.zeros(1,26);a[0,0]=2.
    reward,*_=env.advance(a)
    assert torch.allclose(reward,torch.ones(1)-command_limit_cost((a-a.clamp(-1,1)).abs()))
