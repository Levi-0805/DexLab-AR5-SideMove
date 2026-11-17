"""Historical native skill/chain learning curves with legacy elapsed-reset repair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


def analyze(root,output):
    rows=[json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines() if line.strip()]
    by_iteration={r['iteration']:r for r in rows};times={};offset=previous=0.;resets=[]
    for row in rows:
        if row['elapsed']<previous:
            offset+=previous;resets.append(row['iteration'])
        times[row['iteration']]=offset+row['elapsed'];previous=row['elapsed']
    manifest=json.loads((root/'manifest.json').read_text());evaluations=[];chains=[];hashes={}
    for file in sorted(root.iterdir()):
        match=re.fullmatch(r'(eval|chain)-(\d+)\.json',file.name)
        if not match:continue
        kind,index=match[1],int(match[2]);data=json.loads(file.read_text())
        if index not in times:continue
        upper=times[index+1]-by_iteration[index+1]['seconds'] if index+1 in times else None
        record=dict(iteration=index,samples=by_iteration[index]['samples'],
            elapsed_lower_seconds=times[index],elapsed_upper_seconds=upper,
            timing='Legacy metrics precede validation; next iteration start bounds completion of all validations',
            successes=data['successes'],candidates=data['candidates'],success_rate=data['success_rate'])
        if kind=='eval':
            record['stages']={k:dict(successes=v['successes'],candidates=v['candidates'],
                success_rate=v['successes']/v['candidates'],mean_max_progress=v['mean_max_progress']) for k,v in data['stages'].items()}
            evaluations.append(record)
        else:chains.append(record)
        hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    evaluations.sort(key=lambda r:r['iteration']);chains.sort(key=lambda r:r['iteration'])
    milestones={}
    for k,name in enumerate(('push_receive','open_insert','lift','hold')):
        milestones[name]={str(threshold):next((r for r in evaluations if r['stages'][str(k)]['success_rate']>=threshold),None)
                          for threshold in (.01,.5,.9,.95,.99)}
    chain_milestones={str(threshold):next((r for r in chains if r['success_rate']>=threshold),None) for threshold in (.5,.9,.95,.99)}
    report=dict(source=str(root),config=manifest['config'],bank_sha256=manifest.get('bank_sha256'),
        ppo_real_steps_per_update=manifest['config']['horizon'],wm_real_steps_per_update=8,
        ppo_samples_per_update=manifest['config']['num_envs']*manifest['config']['horizon'],
        wm_samples_per_update=4096*8,wm_U200_ppo_sample_equivalent=25,
        elapsed_reset_iterations=resets,evaluations=evaluations,chains=chains,
        skill_milestones=milestones,chain_milestones=chain_milestones,
        source_sha256=dict(metrics=hashlib.sha256((root/'metrics.jsonl').read_bytes()).hexdigest(),
                           manifest=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),evaluations=hashes),
        interpretation='Use task success versus logged process time AND real transitions. Update indices have an 8x collection-budget difference. Historical PPO uses the old actor inputs; this is context, not a controlled algorithm-only ablation.')
    output.mkdir(parents=True,exist_ok=True)
    (output/'ppo-timeline.json').write_text(json.dumps(report,indent=2)+'\n')
    with (output/'ppo-timeline.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['iteration','samples','hours_lower','hours_upper','push_receive','open_insert','lift','hold'])
        for row in evaluations:
            writer.writerow([row['iteration'],row['samples'],row['elapsed_lower_seconds']/3600,
                row['elapsed_upper_seconds']/3600 if row['elapsed_upper_seconds'] is not None else '',
                *[row['stages'][str(k)]['success_rate'] for k in range(4)]])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppo',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();data=analyze(args.ppo,args.output)
    print(json.dumps({name:{threshold:(dict(iteration=row['iteration'],hours_lower=row['elapsed_lower_seconds']/3600,
        hours_upper=row['elapsed_upper_seconds']/3600 if row['elapsed_upper_seconds'] is not None else None) if row else None)
        for threshold,row in points.items()} for name,points in data['skill_milestones'].items()}))
