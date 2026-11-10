import torch
from ar5.tasks.side_move.stage3_probe_v2 import logic


def state():
    f = lambda x: torch.tensor([x], dtype=torch.float32)
    return dict(pos=torch.tensor([[.30, 0., .73]]), clearance=f(.08), platform_load=f(0), weight=f(9.81),
        bottom_load=torch.tensor([[4., 4.5]]), finger_count=torch.tensor([[1, 2]]), palm_load=torch.tensor([[2., 2.]]),
        body_force=f(0), arm_table_force=f(0), hand_table_force=torch.zeros(1, 2), xy_drift=f(.02),
        height_error=f(.02), tilt=f(.20), yaw_error=f(.10), speed=f(.02), spin=f(.1), reach=torch.zeros(1, 2),
        command_limit_excess=torch.zeros(1, 26), contact_speed=torch.zeros(1, 2), height=f(.55),
        com_edge=f(.05), left_gap=f(.04), height_gain=f(.08), fore_aft=f(.01), lateral=f(.01),
        wrist_margin=torch.ones(1, 2)*.3, hand_orientation_error=torch.zeros(1, 2), thumb_wall=torch.zeros(1, 2))


def terms(s):
    flag = torch.tensor([False])
    return logic.reward(s, torch.zeros(1, 26), flag, flag)[1]


def test_each_real_palm_is_required_with_at_least_five_percent_weight():
    s = state()
    assert logic.success_gate(s).all()
    for side in range(2):
        changed = state()
        changed['palm_load'][0, side] = .48
        assert not logic.success_gate(changed).any()


def test_initial_grip_cannot_succeed_without_an_actual_lift():
    s = state()
    s['height_gain'][:] = .01
    assert not logic.success_gate(s).any()
    s['height_gain'][:] = .08
    assert logic.success_gate(s).all()
    assert logic.HOLD_SECONDS == {3: .5}


def test_loss_of_either_bottom_or_palm_support_reduces_object_income():
    full = terms(state())
    for name in ('bottom_load', 'palm_load'):
        s = state()
        s[name][0, 1] = 0
        lost = terms(s)
        assert lost['object'] < .21*full['object']
        assert lost['stable'] == 0
        assert not logic.success_gate(s).any()


def test_distance_orientation_and_fore_aft_shaping_are_informative():
    s = state()
    near = terms(s)
    s['reach'][0, 1] = .018
    far = terms(s)
    assert far['grasp'] < near['grasp']
    s['hand_orientation_error'][0, 1] = .5
    turned = terms(s)
    assert turned['grasp'] < far['grasp']
    s = state()
    s['fore_aft'][:] = .118
    assert terms(s)['object'] < .02*near['object']


def test_wrist_preference_is_small_and_zero_with_comfortable_margin():
    s = state()
    assert terms(s)['wrist_margin'] == 0
    s['wrist_margin'][0, 1] = .004
    cost = terms(s)['wrist_margin']
    assert -.003 < cost < 0


def test_palm_surface_and_normal_goals_move_with_current_box():
    pos = torch.tensor([[.3, -.2, .62]])
    R = torch.eye(3)[None]
    palm_R = torch.tensor([[[[-1., 0, 0], [0, 1., 0], [0, 0, -1.]],
                            [[1., 0, 0], [0, -1., 0], [0, 0, -1.]]]])
    palms = pos[:, None]+torch.tensor([[[0., .34, .075], [0., -.34, .075]]])
    a = logic.geometry(pos, R, palms, palm_R)
    assert torch.all(a[1] < 1e-6) and torch.all(a[3] > .99999)
    c, s = torch.tensor(.4).cos(), torch.tensor(.4).sin()
    Q = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    shift = torch.tensor([3., -2., 1.])
    b = logic.geometry(pos@Q.T+shift, Q[None], palms@Q.T+shift, Q[None, None]@palm_R)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=6e-7, rtol=0)
