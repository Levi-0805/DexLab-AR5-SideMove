from scripts.side_move.robust_v4_analyze_brief import analyze


def sample():
    return dict(level=2,new_domain=dict(candidates=128,entered=[20,20,15,14],stage_completions=[20,15,14,14],success_rate=14/128,
        bins={'0':dict(candidates=16,successes=1,rate=1/16)}),promotion=dict(level=2,coverage=20/128,chain_rate=14/128,worst_bin=1/16,old_drop=0,streak=0,next_level=2,rolled_back=False))


def test_brief_identifies_initialization_loss_and_keeps_global_denominator():
    text=analyze(sample())
    assert '起点资格与接近：108' in text
    assert '起点覆盖率不足 95%' in text and '最差分区不足 70%' in text
    assert 'X负向、Y负向、Yaw负向' in text


def test_brief_does_not_compare_rates_across_changed_domains():
    current=sample();previous=sample();previous['level']=1
    text=analyze(current,previous)
    assert '范围不同' in text and '相对上一次简报变化' not in text


def test_completed_maximum_domain_does_not_invent_another_domain_or_failure():
    brief=sample();brief['level']=3
    brief['new_domain'].update(entered=[128]*4,stage_completions=[128]*4,success_rate=1.)
    brief['promotion'].update(level=3,next_level=3,coverage=1.,chain_rate=1.,worst_bin=1.,streak=3)
    text=analyze(brief)
    assert '所有候选均完成' in text and '最大范围开发门槛已达到' in text
    assert '下一档' not in text


def test_gentle_rollback_names_expanded_domain_and_reports_measured_motion():
    b=sample();b['promotion'].update(rolled_back=True,gentle_anchor_drop=.06)
    b['new_domain']['motion_metrics']={'stages':{'0':{'box_speed_mps':{'p95':.25},'hand_contact_speed_mps':{'p95':.3},'hand_force_weight_ratio':{'p95':2.}}}}
    text=analyze(b)
    assert '扩展范围相对温和训练基线' in text and '0.250 m/s' in text and '含失败轨迹' in text
