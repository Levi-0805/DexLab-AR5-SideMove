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
