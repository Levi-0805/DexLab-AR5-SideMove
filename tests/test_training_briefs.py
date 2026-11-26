import json
from pathlib import Path
import pytest
from scripts.side_move.training_briefs import analyze, render, tick, wilson


def record(n, elapsed=1.):
    return dict(iteration=n, samples=n*65536, seconds=60., elapsed=elapsed, gpu_free_mb=3000.,
                stages={str(k):dict(rolling_success=.9, rolling_episodes=50,
                    reward_mean=.1, actor_lr=5e-5, kl_mean=.02, rollout_fraction=.25) for k in range(4)})


def evaluation(wins=0):
    return dict(candidates=64, successes=wins, object_write_attempts=0,
                training_state_restore_max_error=0., entered=[64,0,0,0],
                stage_completions=[0,0,0,0],
                stages={str(k):dict(candidates=64,successes=wins) for k in range(4)})


def write(path, value):
    path.write_text(json.dumps(value))


def fixture_run(tmp_path, iteration=500):
    write(tmp_path/'status.json', record(iteration))
    write(tmp_path/'manifest.json', {'recipe':'test-only'})
    (tmp_path/'metrics.jsonl').write_text(json.dumps(record(iteration))+'\n')
    return tmp_path


def test_zero_success_is_not_zero_uncertainty_or_training_success():
    report=analyze([record(500)],evaluation(),evaluation(),evaluation(),500,500)
    assert report['chain']['rate']==0 and report['chain']['wilson95'][1]>.05
    assert report['stages'][0]['training_rolling_success']==.9
    assert report['stages'][0]['deterministic']['rate']==0
    text=render(report,1500)
    assert '尚未观察到完整四阶段连续成功' in text
    assert '没有进入的后续阶段不能按零能力解释' in text
    assert '真实成功率为 100%' not in text


def test_interval_comparison_does_not_subtract_resume_elapsed():
    previous=analyze([record(500)],evaluation(10),evaluation(10),evaluation(10),500,500)
    report=analyze([record(500,30000),record(501,60),record(1000,30000)],
                   evaluation(20),evaluation(15),evaluation(12),1000,500,previous)
    assert report['window_updates']==2 and report['rollout_optimizer_seconds']==120
    assert report['stages'][0]['deterministic_delta_pp']==pytest.approx(15.625)
    assert report['chain']['delta_pp']==pytest.approx(3.125)


def test_invalid_physics_audit_blocks_success_claim():
    bad=evaluation(64);bad['object_write_attempts']=1
    report=analyze([record(500)],evaluation(64),evaluation(64),bad,500,500)
    assert not report['valid']
    assert '有效性检查未通过' in render(report,1500)
    with pytest.raises(ValueError):wilson(65,64)


def test_checkpoint_archived_before_eval_and_reports_wait_for_all_three(tmp_path):
    run=fixture_run(tmp_path)
    (run/'model-500.pt').write_bytes(b'exact milestone checkpoint')
    assert not tick(run)
    folder=run/'briefs/update-500'
    assert (folder/'checkpoint.pt').read_bytes()==b'exact milestone checkpoint'
    assert not (folder/'report.json').exists()
    (run/'model-500.pt').unlink()  # Simulate the learner rotating old snapshots.
    write(run/'eval-500.json',evaluation())
    write(run/'chain-500.json',evaluation())
    assert not tick(run)
    assert not (folder/'report.json').exists()
    write(run/'eval-noisy-500.json',evaluation())
    assert not tick(run)
    assert json.loads((folder/'report.json').read_text())['valid']
    assert (folder/'brief.md').exists()
    before=(folder/'report.json').read_bytes()
    tick(run)
    assert (folder/'report.json').read_bytes()==before  # Idempotent, no repeated notifications.


def test_never_substitute_later_checkpoint(tmp_path):
    run=fixture_run(tmp_path)
    (run/'model-510.pt').write_bytes(b'wrong iteration')
    for name in ('eval-500.json','eval-noisy-500.json','chain-500.json'):
        write(run/name,evaluation(64))
    tick(run)
    folder=run/'briefs/update-500'
    report=json.loads((folder/'report.json').read_text())
    assert not report['checkpoint_archived'] and not report['valid']
    assert not (folder/'checkpoint.pt').exists()


def test_final_completion_and_stop_recommendation(tmp_path):
    run=fixture_run(tmp_path)
    for n in (500,1000,1500):
        write(run/'status.json',record(n))
        (run/'metrics.jsonl').write_text(json.dumps(record(n))+'\n')
        (run/f'model-{n}.pt').write_bytes(f'checkpoint {n}'.encode())
        for prefix in ('eval','eval-noisy','chain'):
            write(run/f'{prefix}-{n}.json',evaluation(64))
        assert tick(run)==(n==1500)
    final=(run/'briefs/update-1500/brief.md').read_text()
    assert '首轮 1500 轮预算已结束' in final
    assert json.loads((run/'briefs/watcher_status.json').read_text())['milestones']==[500,1000,1500]


def test_watcher_waits_for_first_learner_status(tmp_path):
    assert tick(tmp_path) is False
    assert not (tmp_path/'briefs').exists()
