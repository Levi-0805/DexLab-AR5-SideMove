"""Summarize equal-update native learning pilots; do not infer convergence speed."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(root):
    result = dict(protocol=json.loads((root/'online/protocol.json').read_text()), arms={})
    for arm in ('private','shared'):
        path = root/'online'/arm
        manifest = json.loads((path/'manifest.json').read_text())
        metrics = [json.loads(line) for line in (path/'metrics.jsonl').read_text().splitlines() if line.strip()]
        post_warmup = [row for row in metrics if not row['warmup']]
        skills = json.loads((path/'eval-200.json').read_text())
        recovered = path/'eval-recovered-200.json'
        effective = json.loads(recovered.read_text()) if recovered.exists() else skills
        chain = json.loads((path/'chain-200.json').read_text())
        learner_activity = {}
        for k in range(4):
            attempted = [row['stages'][str(k)] for row in post_warmup if 'accepted' in row['stages'][str(k)]]
            learner_activity[k] = dict(
                accepted_updates=max((row.get('policy_updates', 0) for row in attempted), default=0),
                attempted_updates=len(attempted), rejected_updates=sum(not row['accepted'] for row in attempted),
                model_ready_fraction=sum(row['wm_ready_by_stage'][k] for row in post_warmup)/len(post_warmup),
                final_actor_lr=attempted[-1]['actor_lr'] if attempted else None)
        result['arms'][arm] = dict(scope=manifest['world_model_scope'],
            parameters=manifest['world_model_parameters'], iteration=metrics[-1]['iteration'],
            transitions=metrics[-1]['samples'], elapsed=json.loads((path/'exit.json').read_text())['elapsed'],
            process_time=json.loads((path/'process-time.json').read_text()),
            fresh_start=json.loads((path/'fresh-start-proof.json').read_text()),
            invalid_transitions=sum(row['invalid_transitions'] for row in metrics),
            median_iteration_seconds=statistics.median(row['seconds'] for row in post_warmup),
            median_collect_seconds=statistics.median(row['collect_seconds'] for row in post_warmup),
            median_model_seconds=statistics.median(row['model_seconds'] for row in post_warmup),
            median_policy_seconds=statistics.median(row['policy_seconds'] for row in post_warmup),
            learner_activity=learner_activity,
            native_skills_raw=skills, native_skills_effective=effective, full_chain=chain,
            final_status=metrics[-1])
    result['interpretation'] = 'One paired seed at equal native samples; compare real success. Update speed is not time to convergence.'
    output=root/'online/pilot-report.json'; temporary=output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(output)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    report=summarize(parser.parse_args().run_root)
    print(json.dumps({name:dict(seconds=row['elapsed'], chain=row['full_chain']['success_rate'],
        skills={k:v['successes']/v['candidates'] for k,v in row['native_skills_effective']['stages'].items()})
        for name,row in report['arms'].items()}))
