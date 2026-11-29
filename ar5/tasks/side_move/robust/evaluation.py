"""Unassisted chain evaluation with spatial denominators and no replay leakage."""
import torch
from ..joint.evaluation import evaluate
from ..joint.state import capture
from .approach import approach
from .gentle import MotionMetrics


@torch.no_grad()
def evaluate_domain(env,bundle,payload,domain,seed,stochastic=False,final_test=False,from_home=False):
    # Old-domain model selection also reserves the second half of the
    # original held-out bank for final testing.
    old_slice=slice(256,None) if final_test else slice(None,256)
    new_payload=dict(payload,holdout=payload['holdout'][:,old_slice],holdout_groups=payload['holdout_groups'][:,old_slice])
    if domain is not None:
        count=min(512,len(domain['states']))
        if not count:raise ValueError('A domain has no qualified starts')
        new_payload=dict(payload,holdout=payload['holdout'][:,:count].clone(),holdout_groups=payload['holdout_groups'][:,:count].clone())
        new_payload['holdout'][0]=domain['states'][:count]
        new_payload['holdout_groups'][0].zero_()
    else:count=new_payload['holdout'].shape[1]
    scored=min(256,env.num_envs,count)
    selected=torch.randperm(count,generator=torch.Generator().manual_seed(seed))[:scored]
    alive=torch.arange(env.num_envs,device=env.device)<scored
    winners=torch.zeros_like(alive);advance=env.advance;motion=MotionMetrics()
    approach_valid=None
    def initialize(states,ids,stages):
        nonlocal approach_valid
        repeat=torch.arange(env.num_envs)%scored
        proposals=domain['proposals'][selected][repeat]
        approach_valid=approach(env,proposals,domain['canonical']).to(env.device)
        alive.logical_and_(approach_valid)
        before=capture(env.base,ids)
        env.enter(ids,stages)
        assert torch.equal(before,capture(env.base,ids)),'Approach/PPO handoff changed physics'
        return approach_valid
    context=getattr(env,'robust_curriculum',None)
    if context:context.evaluating=True
    def observed(action):
        stage=env.stage.clone();result=advance(action);_,success,failed,timeout,info=result
        motion.observe(env,stage,alive,info['state'])
        final=success&~failed&(stage==3);winners.logical_or_(alive&final)
        alive.logical_and_(~(failed|timeout|final))
        return result
    env.advance=observed
    try:report,_=evaluate(env,bundle,new_payload,seed,chain=True,stochastic=stochastic,initialization=initialize if from_home else None)
    finally:
        env.advance=advance
        if context:context.evaluating=False
    report['scope']='original narrow-domain regression' if domain is None else ('expanded fixed-table chain, continuous approach from fixed home'if from_home else 'expanded fixed-table chain, from measured pregrasp')
    if approach_valid is not None:report['approach_successes']=int(approach_valid[:scored].sum())
    report['motion_metrics']=motion.report()
    report['bins']={}
    if domain is not None:
        metadata=domain['metadata'][:count]
        report['conditional_success_rate']=report['success_rate']
        level=metadata[0]['level'];ledger=[m for m in domain['report']['ledger']if m['level']==level]
        full_qualified_scored=scored==len(domain['metadata'])
        for cell in range(domain['report'].get('bins_by_level',{}).get(str(level),8)):
            mask=torch.tensor([metadata[int(i)]['bin']==cell for i in selected],device=env.device)
            wins=int((winners[:scored]&mask).sum());tested=int(mask.sum())
            proposed=sum(m['bin']==cell for m in ledger)
            denominator=proposed if full_qualified_scored else tested
            report['bins'][str(cell)]=dict(successes=wins,candidates=denominator,qualified_tested=tested,proposed=proposed,rate=wins/max(1,denominator))
        report['requested_candidates']=len(ledger)
        report['initialization_coverage']=len(domain['metadata'])/max(1,len(ledger))
        report['all_qualified_starts_tested']=full_qualified_scored
        if full_qualified_scored:
            report['candidates']=len(ledger);report['success_rate']=report['successes']/max(1,len(ledger))
        report['approach_from_home_validated']=domain['report']['approach_from_home_validated']
        report['split']=domain['report']['split']
    return report
