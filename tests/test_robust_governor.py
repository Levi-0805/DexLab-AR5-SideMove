from scripts.side_move.robust_v4_governor import decide


def test_finished_budget_extends_without_calling_it_goal_completion():
    status=dict(iteration=6000,level=5);sup=dict(phase='train',target=6000)
    assert decide(status,dict(level=5,chain_rate=.85),sup)=='extend_budget'
    assert decide(status,dict(level=5,chain_rate=.85),dict(sup,phase='stopped_by_request')) is None


def test_geometry_blocks_further_repetition_only_after_current_range_passes():
    status=dict(iteration=450,level=6);sup=dict(phase='train',target=6000)
    promotion=dict(level=6,chain_rate=.91,blocked_next_level=dict(level=7,coverage=.8))
    assert decide(status,promotion,sup)=='geometry_review'
    assert decide(status,dict(promotion,chain_rate=.90),sup) is None
    assert decide(dict(status,level=5),promotion,sup) is None
    assert decide(status,dict(promotion,rolled_back=True),sup) is None


def test_last_domain_candidate_keeps_the_reserved_test_path():
    status=dict(iteration=6000,level=9);sup=dict(phase='train',target=6000)
    assert decide(status,dict(iteration=6000,level=9,chain_rate=.95,old_drop=.01),sup) is None
    assert decide(status,dict(iteration=5950,level=9,chain_rate=.95,old_drop=.01),sup)=='extend_budget'
    assert decide(status,dict(level=9,chain_rate=.95,old_drop=.08),sup)=='extend_budget'
