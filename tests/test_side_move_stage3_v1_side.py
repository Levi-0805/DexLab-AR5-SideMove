import pytest
import torch
from ar5.tasks.side_move.stage3_probe_v1_side import logic


def supported_lift():
    f=lambda v:torch.tensor([v],dtype=torch.float32)
    return dict(weight=f(9.81),bottom_load=torch.tensor([[4.,4.5]]),finger_count=torch.tensor([[1,2]]),
        palm_load=torch.zeros(1,2),side_support_load=torch.tensor([[2.,3.]]),
        body_force=f(0),arm_table_force=f(0),hand_table_force=torch.zeros(1,2),
        clearance=f(.08),platform_load=f(0),xy_drift=f(.07),height_error=f(.06),
        tilt=f(.2),yaw_error=f(.25),speed=f(.02),spin=f(.1))


def test_thumb_side_support_can_replace_a_protrusion_blocked_palm():
    s=supported_lift()
    assert not logic.palm_success_gate(s,3).any()
    assert logic.success_gate(s,3).all()
    s['side_support_load'][0,1]=.01
    assert not logic.success_gate(s,3).any()


@pytest.mark.parametrize('key,value',[
    ('bottom_load',torch.tensor([[0.,9.]])),('finger_count',torch.tensor([[0,4]])),
    ('platform_load',torch.tensor([2.])),('clearance',torch.tensor([.02])),
    ('body_force',torch.tensor([3.])),('arm_table_force',torch.tensor([3.])),
    ('hand_table_force',torch.tensor([[2.,2.]])),('speed',torch.tensor([.2]))])
def test_side_squeeze_cannot_replace_lift_bottom_support_or_safe_retention(key,value):
    s=supported_lift();s[key]=value
    assert not logic.success_gate(s,3).any()


def test_side_contact_classification_excludes_bottom_long_fingers_and_off_wall_contacts():
    p=torch.zeros(1,34,16,3);f=torch.zeros_like(p)
    p[:,0,0,1]=.32;f[:,0,0,1]=-2.  # Left palm.
    p[:,19,0,1]=-.32;f[:,19,0,1]=3.  # Right thumb Link1.
    p[:,1,0]=torch.tensor([0.,.32,-.0625]);f[:,1,0,2]=20.  # Thumb bottom normal.
    p[:,2,0]=torch.tensor([0.,.32,.15]);f[:,2,0,1]=-30.  # Above side wall.
    p[:,5,0,1]=.32;f[:,5,0,1]=-40.  # Long-finger side wall.
    palms,thumbs=logic.side_contacts(p,f)
    torch.testing.assert_close(palms,torch.tensor([[2.,0.]]))
    torch.testing.assert_close(thumbs,torch.tensor([[0.,3.]]))
