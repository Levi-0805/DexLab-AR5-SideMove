import copy
import torch
from ar5.tasks.side_move.joint import holding
from ar5.tasks.side_move.joint.migration import fork_three,digest
from ar5.tasks.side_move.joint.bank import ResetBank
from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
from ar5.tasks.side_move.joint.state import STATE_DIM


def state(n=1):
    f=lambda x:torch.full((n,),float(x))
    return dict(clearance=f(.06),platform_load=f(0),weight=f(10),bottom_load=torch.ones(n,2)*4,
        finger_count=torch.ones(n,2,dtype=torch.long),palm_load=torch.zeros(n,2),
        side_support_load=torch.ones(n,2),body_force=f(0),arm_table_force=f(0),hand_table_force=torch.zeros(n,2),
        xy_drift=f(0),height_error=f(0),tilt=f(.05),yaw_error=f(0),speed=f(.02),spin=f(.1),
        contact_speed=torch.zeros(n,2),command_limit_excess=torch.zeros(n,26),thumb_wall=torch.ones(n,2)*40)


def run_window(bad=(),hard_bad=()):
    w=holding.HoldWindow(1,'cpu');result=[]
    for i in range(150):
        result.append(bool(w.update(torch.tensor([i not in hard_bad]),torch.tensor([i not in bad]),torch.tensor([True]))))
    return w,result


def test_three_real_seconds_required_with_bilateral_side_support():
    s=state();hard,soft=holding.gates(s)
    assert hard.all() and soft.all()  # Thumb support can replace both absent palms.
    w,r=run_window();assert not any(r[:-1]) and r[-1] and w.count==150


def test_short_chatter_tolerated_but_duty_cycle_and_long_gap_are_not():
    _,r=run_window([10,30,50,70,90,110,130]);assert r[-1]
    _,r=run_window([10,30,50,70,90,110,130,140]);assert not any(r)
    _,r=run_window(range(60,66));assert not any(r)
    _,r=run_window([149]);assert not r[-1]  # End on a genuine supported frame.


def test_even_one_hard_airborne_or_pose_violation_erases_window():
    _,r=run_window(hard_bad=[70]);assert not any(r)
    s=state();s['platform_load'][:]=1.;assert not holding.gates(s)[0].any()
    s=state();s['clearance'][:]=0.;assert not holding.gates(s)[0].any()
    s=state();s['xy_drift'][:]=.19;assert not holding.gates(s)[0].any()
    s=state();s['speed'][:]=.40;assert not holding.gates(s)[0].any()


def test_real_long_finger_support_and_both_sides_remain_required():
    for key,val in [('bottom_load',torch.tensor([[0.,10.]])),('finger_count',torch.tensor([[0,4]])),
                    ('side_support_load',torch.tensor([[0.,20.]]))]:
        s=state();s[key]=val
        assert not holding.gates(s)[1].any()


def test_partial_reset_and_evaluation_state_restore_preserve_other_windows():
    w=holding.HoldWindow(2,'cpu');yes=torch.ones(2,dtype=torch.bool)
    for _ in range(100):w.update(yes,yes,yes)
    saved=w.state_dict();w.reset(torch.tensor([1]));assert w.count.tolist()==[100,0]
    for _ in range(50):last=w.update(yes,yes,yes)
    assert last.tolist()==[True,False]
    w.load_state_dict(saved);assert w.count.tolist()==[100,100]
    for _ in range(50):last=w.update(yes,yes,yes)
    assert last.all()


def test_holding_reward_accepts_thumb_support_and_preserves_entry_pose():
    s=state();z=torch.zeros(1,26);no=torch.tensor([False])
    a,terms=holding.reward(s,z,no,no)
    assert terms['thumb_clearance']==0
    palm=copy.deepcopy(s);palm['palm_load'][:]=1.;palm['thumb_wall'][:]=0
    b,_=holding.reward(palm,z,no,no);torch.testing.assert_close(a,b)
    moved=copy.deepcopy(s);moved['xy_drift'][:]=.12
    c,_=holding.reward(moved,z,no,no);assert c<a
    high=copy.deepcopy(s);high['side_support_load'][:]=1000
    d,_=holding.reward(high,z,no,no);torch.testing.assert_close(a,d)
    unilateral=copy.deepcopy(s);unilateral['side_support_load'][:,0]=0
    e,_=holding.reward(unilateral,z,no,no);assert e<a


def test_hold_exploration_stays_nonzero_and_reduces_only_with_actual_support():
    s=state();torch.testing.assert_close(holding.noise_factor(s),torch.tensor([.5]))
    s['bottom_load'][:]=0;torch.testing.assert_close(holding.noise_factor(s),torch.tensor([1.]))


def test_explicit_migration_keeps_three_learners_and_does_not_copy_stage4():
    torch.set_num_threads(2)
    ready=torch.zeros(4,26);scale=torch.ones_like(ready);std=torch.full_like(ready,.05)
    old=IndependentBundle(165,ready,scale,std,42)
    cfg=dict(actor_lr=5e-5,critic_lr=3e-4,epochs=1,minibatch=16,target_kl=.025,clip=.2)
    oldppo=IndependentPPO(old,cfg)
    # Real optimizer moments, not empty state dictionaries.
    for k in range(4):
        loss=sum(p.square().sum() for p in old.policies[k].actor.parameters())
        loss.backward();oldppo.actor_opts[k].step();oldppo.actor_opts[k].zero_grad()
        loss=sum(p.square().sum() for p in old.policies[k].critic.parameters())
        loss.backward();oldppo.critic_opts[k].step();oldppo.critic_opts[k].zero_grad()
    seed=torch.randn(4,32,STATE_DIM);groups=torch.ones(4,32,dtype=torch.long)
    oldbank=ResetBank(seed,groups);oldbank.stage_episodes[:]=200;oldbank.stage_wins[:]=99
    oldppo.samples[:]=12345
    saved=dict(manifest=dict(recipe='sidemove-joint-lhtb-v1',action_scale=scale.tolist()),iteration=2200,
               model=old.state_dict(),ppo=oldppo.state_dict(),bank=oldbank.state_dict())
    ready[3]=.25;new=IndependentBundle(165,ready,scale,std,43);ppo=IndependentPPO(new,cfg)
    newseed=seed.clone();newseed[3]=77;bank=ResetBank(newseed,groups)
    fourth=digest(new.policies[3]);receipt=fork_three(new,ppo,bank,saved,scale)
    assert receipt['transferred_stages']==[1,2,3] and digest(new.policies[3])==fourth
    for k in range(3):
        assert digest(new.policies[k])==digest(old.policies[k])
        assert ppo.actor_opts[k].state and ppo.critic_opts[k].state
        assert ppo.samples[k]==12345
    assert not ppo.actor_opts[3].state and not ppo.critic_opts[3].state and ppo.samples[3]==0
    assert bank.stage_wins.tolist()==[99,99,99,0] and (bank.seed[3]==77).all()
