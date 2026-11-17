import importlib.util
import json
from pathlib import Path

module_path = Path(__file__).resolve().parents[1] / 'scripts/side_move/compare_supermimic.py'
spec = importlib.util.spec_from_file_location('comparison', module_path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def test_legacy_resume_clock_keeps_all_active_runtime():
    r = [dict(iteration=i, elapsed=t) for i, t in enumerate((10, 20, 30, 11, 21), 1)]
    assert module.timeline(r) == {1:10, 2:20, 3:30, 4:41, 5:51}


def test_fast_iterations_without_native_chain_success_do_not_establish_speedup(tmp_path):
    old, new = tmp_path/'old', tmp_path/'new'; old.mkdir(); new.mkdir()
    for p, seconds in ((old, 20), (new, 2)):
        (p/'metrics.jsonl').write_text(json.dumps(dict(iteration=100, elapsed=seconds*100, seconds=seconds))+'\n')
    (old/'chain-100.json').write_text(json.dumps(dict(successes=256, candidates=256, success_rate=1.)))
    result = module.compare(old, new)
    assert result['improved_convergence_established'] is False
    assert result['convergence_speedup']['0.95'] is None
    (new/'chain-100.json').write_text(json.dumps(dict(successes=255, candidates=256, success_rate=255/256, elapsed=250.)))
    result = module.compare(old, new)
    assert result['improved_convergence_established'] is True
    assert result['convergence_speedup']['0.99'] == 8
