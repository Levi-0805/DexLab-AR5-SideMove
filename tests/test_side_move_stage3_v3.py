import copy
import torch
import pytest
from ar5.tasks.side_move.stage3_probe_v3 import logic
from ar5.tasks.side_move.stage3_probe_v3.bank import validate_payload


def state():
    f = lambda x: torch.tensor([x], dtype=torch.float32)
    return dict(pos=torch.tensor([[.30, -.164, .607]]), weight=f(9.81), bottom_load=torch.tensor([[2.2, 4.5]]),
        finger_count=torch.tensor([[2, 3]]), palm_load=torch.zeros(1, 2), platform_load=f(16.),
        body_force=f(0), arm_table_force=f(0), hand_table_force=torch.zeros(1, 2), support_x=torch.zeros(1, 2),
        left_gap=f(.035), roll=f(.12), tilt=f(.12), com_edge=f(.045), speed=f(.01), spin=f(.06),
        x_error=f(0), yaw=f(-.03), clearance=f(-.047), fore_aft=f(0), lateral=f(0), yaw_error=f(0),
        reach=torch.tensor([[.020, .035]]), hand_orientation_error=torch.tensor([[.15, .20]]),
        thumb_clearance=torch.tensor([[-.025, -.040]]), wrist_margin=torch.tensor([[.40, .11]]),
        contact_speed=torch.zeros(1, 2), command_limit_excess=torch.zeros(1, 26),
        height_gain=f(0), xy_drift=f(0), height_error=f(-.10), height=f(.55))


def terms(s):
    flag = torch.tensor([False])
    return logic.reward(s, torch.zeros(1, 26), flag, flag)[1]


def payload():
    n = 2
    states = {k:torch.zeros(n, d) for k,d in dict(q=46, qd=46, target=26, box=13, table=7, dr=6).items()}
    return dict(recipe='s3-v3', stage=3, validated=True, states=states, joint_names=[str(i) for i in range(46)],
        provenance=dict(origin='unmodified successful Stage2 policy terminals', state_transformations=[],
                        stage2_recipe='s2-v2', all_complete_stage2_terminal_gates=True),
        stage2_proof=dict(terminal_gate=torch.ones(n, dtype=torch.bool), opened=torch.ones(n, dtype=torch.bool),
                          dwell=torch.full((n,), 15)))


def test_real_insertion_endpoint_with_zero_palms_is_a_valid_start():
    s = state()
    assert logic.initial_gate(s).all()
    s['platform_load'][:] = 0
    s['palm_load'][:] = 75.
    assert not logic.initial_gate(s).any()


def test_bank_rejects_relocation_pregrasp_and_missing_history():
    p = payload()
    assert validate_payload(p, 2) is p
    for field, value in [('origin', 'synthetic grasp'), ('state_transformations', ['translate table']),
                         ('all_complete_stage2_terminal_gates', False)]:
        changed = copy.deepcopy(p)
        changed['provenance'][field] = value
        with pytest.raises(ValueError):
            validate_payload(changed, 2)
    for field, value in [('opened', False), ('terminal_gate', False), ('dwell', 14)]:
        changed = copy.deepcopy(p)
        changed['stage2_proof'][field][0] = value
        with pytest.raises(ValueError):
            validate_payload(changed, 2)
    with pytest.raises(ValueError):
        validate_payload(p, 8192)


def test_lifting_has_a_direct_slope_before_any_palm_contact():
    s = state()
    a = terms(s)
    s['clearance'] += .010
    b = terms(s)
    assert b['object'] > a['object'] > 0
    assert a['stable'] == 0
    assert not logic.success_gate(s).any()


def test_approach_cost_has_equal_nonzero_slope_before_contact():
    s = state()
    scores = []
    for distance in (.045, .035, .025):
        s['reach'][:] = distance
        scores.append(terms(s)['approach'])
    assert scores[0] < scores[1] < scores[2]
    torch.testing.assert_close(scores[1]-scores[0], scores[2]-scores[1])


def test_thumb_clearance_gives_income_before_first_palm_force():
    s = state()
    a = terms(s)['grasp']
    s['thumb_clearance'] += .025
    assert terms(s)['grasp'] > a


def test_full_success_still_requires_each_palm_and_an_actual_lift():
    s = state()
    s.update(clearance=torch.tensor([.08]), platform_load=torch.tensor([0.]), height_gain=torch.tensor([.10]),
             bottom_load=torch.tensor([[4., 5.]]), palm_load=torch.tensor([[1., 1.]]),
             height_error=torch.tensor([0.]), speed=torch.tensor([.02]))
    assert logic.success_gate(s).all()
    s['palm_load'][0, 1] = 0
    assert not logic.success_gate(s).any()
    s['palm_load'][:] = 1.
    s['height_gain'][:] = 0
    assert not logic.success_gate(s).any()


def test_thumb_geometry_is_invariant_to_rigid_scene_transforms():
    pos = torch.tensor([[.3, -.16, .607]])
    R = torch.eye(3)[None]
    palm_R = torch.diag_embed(torch.tensor([[[-1., 1., -1.], [1., -1., -1.]]]))
    palms = pos[:, None]+torch.tensor([[[0., .35, .08], [0., -.35, .08]]])
    tips = palms[:, :, None]+torch.tensor([[[[0., -.06, -.05], [0., -.05, -.06]],
                                            [[0., .06, -.05], [0., .05, -.06]]]])
    a = logic.thumb_clearance(pos, R, palms, palm_R, tips)
    theta = torch.tensor(.6)
    Q = torch.tensor([[theta.cos(), -theta.sin(), 0], [theta.sin(), theta.cos(), 0], [0, 0, 1.]])
    shift = torch.tensor([2., -4., 1.])
    b = logic.thumb_clearance(pos@Q.T+shift, Q[None], palms@Q.T+shift,
                              Q[None, None]@palm_R, tips@Q.T+shift)
    torch.testing.assert_close(a, b, atol=5e-7, rtol=0)
