import torch
from ar5.tasks.side_move.wholehand import distal_thumb_side,wholehand_quality
from ar5.tasks.side_move.wholehand_merge import initialize_hand_heads
from ar5.tasks.side_move.joint.ppo import IndependentBundle


def test_distal_thumb_excludes_palm_proximal_bottom_and_opposite_force():
    p=torch.zeros(1,34,1,3);f=torch.zeros_like(p)
    p[:,:17,:,1]=.320;p[:,17:,:,1]=-.320
    f[:,[0,1,2,3,4],:,1]=-1.;f[:,[17,18,19,20,21],:,1]=1.
    result=distal_thumb_side(p,f,torch.zeros(1,3),torch.eye(3)[None])
    torch.testing.assert_close(result,torch.tensor([[2.,2.]]))
    p[:,3:5,:,2]=-.08;f[:,20:22,:,1]=-1.
    assert not distal_thumb_side(p,f,torch.zeros(1,3),torch.eye(3)[None]).any()


def test_wholehand_requires_both_distal_thumbs_natural_pose_and_four_fingers():
    load=torch.ones(4,2,4);thumb=torch.ones(4,2);q=torch.tensor([.89,.24]).expand(4,2,2).clone();w=torch.ones(4)*9.81
    thumb[1,1]=0.;q[2,:,1]=.85;load[3,0]=torch.tensor([3.7,.1,.1,.1])
    assert wholehand_quality(load,thumb,q,w)['qualified'].tolist()==[True,False,False,False]


def test_teacher_initialization_preserves_all_arm_outputs_and_early_stages():
    torch.set_num_threads(2);ready=torch.zeros(4,26);scale=torch.ones_like(ready);std=scale*.03
    model=IndependentBundle(165,ready,scale,std)
    obs=torch.randn(128,165);obs[:,-4:]=torch.nn.functional.one_hot(torch.arange(128)%4,4)
    targets=torch.rand(128,26)*.5
    hands=torch.tensor([*range(7,13),*range(20,26)])
    result=initialize_hand_heads(model,obs,targets,scale,hands)
    assert result['2']['samples']==32 and result['3']['samples']==32
