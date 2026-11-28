"""Held-out skill scores and no-reset full-chain scores, isolated from training."""
import torch
from .state import capture


def score(report):
    """Generated starts cannot hide failure on actual predecessor endpoints."""
    all_rates=[];real=[]
    for row in report['stages'].values():
        all_rates.append(row['successes']/row['candidates'])
        for group,values in row['groups'].items():
            if int(group)==1:real.append(values['successes']/values['candidates'])
    return min(real or all_rates),min(all_rates),report['success_rate']


@torch.no_grad()
def evaluate(env,bundle,payload,seed,chain=False,stochastic=False,initialization=None):
    from .bootstrap import guards,unguard
    ids=torch.arange(env.num_envs,device=env.device)
    saved_physics=capture(env.base,ids)
    servo=env.base.servo
    saved_servo=servo.capture(ids) if servo is not None else None
    saved_obs=env.observation().clone()
    names=('stage','opened','initial_right_z','start_pos','goal_pos','start_yaw','chain_origin','bank_source','bank_index','bank_group')
    saved={name:getattr(env,name).clone() for name in names}
    base_names=('age','dwell','had_push','had_receive')
    saved_base={name:getattr(env.base,name).clone() for name in base_names}
    saved_hold=env.hold_window.state_dict() if env.hold_window is not None else None
    rng,crng=torch.get_rng_state(),torch.cuda.get_rng_state_all()
    if stochastic:torch.manual_seed(seed+7);torch.cuda.manual_seed_all(seed+7)
    generator=torch.Generator().manual_seed(seed)
    pools=payload['holdout'];pool_groups=payload['holdout_groups']
    states=[];stages=[];families=[]
    if chain:
        scored=min(256,env.num_envs,len(pools[0]))
        ix=torch.randperm(len(pools[0]),generator=generator)[:scored]
        states=pools[0,ix];stages=torch.zeros(scored,dtype=torch.long);families=torch.zeros_like(stages)
    else:
        per_stage=min(env.num_envs//4,pools.shape[1])
        if not per_stage:raise ValueError('At least four evaluation environments are required')
        for k in range(4):
            present=pool_groups[k].unique();selected=[]
            for j,group in enumerate(present):
                candidates=(pool_groups[k]==group).nonzero().flatten()
                count=per_stage//len(present)+(j<per_stage%len(present))
                selected.append(candidates[torch.randperm(len(candidates),generator=generator)[:count]])
            ix=torch.cat(selected)
            states.append(pools[k,ix]);stages.append(torch.full((len(ix),),k));families.append(pool_groups[k,ix])
        states=torch.cat(states);stages=torch.cat(stages);families=torch.cat(families);scored=len(states)
    repeat=torch.arange(env.num_envs)%scored
    initialization_valid=None
    if initialization is None:
        env.restore(states[repeat],ids,stages[repeat].to(env.device))
    else:
        initialization_valid=initialization(states[repeat],ids,stages[repeat].to(env.device))
    original,attempted=guards(env)
    alive=torch.arange(env.num_envs,device=env.device)<scored
    wins=torch.zeros_like(alive);failed_ever=torch.zeros_like(alive)
    if initialization_valid is not None:
        failed_ever|=alive&~initialization_valid
        alive &= initialization_valid
    start_stage=env.stage.clone()
    reached=torch.ones(scored,dtype=torch.bool,device=env.device)if initialization_valid is None else initialization_valid[:scored]
    entered=[int(((start_stage[:scored]==k)&reached).sum()) for k in range(4)];completions=[0]*4
    max_progress=torch.zeros(env.num_envs,device=env.device)
    palm_seen=torch.zeros(env.num_envs,2,dtype=torch.bool,device=env.device)
    last_clearance=torch.zeros(env.num_envs,device=env.device)
    max_steps=1800 if chain else int(env.max_steps.max())
    try:
        for _ in range(max_steps):
            old_stage=env.stage.clone();s=env.state()
            action=bundle.act(env.observation(s),env.noise_factor(s),deterministic=not stochastic)[0]
            action[~alive]=env.base.targets[~alive]/env.scale[env.stage[~alive]]
            _,success,failed,timeout,info=env.advance(action)
            current=alive&success&~failed
            palm_seen|=alive[:,None]&(info['state']['palm_load']>.015*info['state']['weight'][:,None])
            max_progress=torch.maximum(max_progress,torch.where(alive,info['progress'],0.))
            last_clearance=torch.where(alive,info['state']['clearance'],last_clearance)
            failed_ever|=alive&failed
            if chain:
                for k in range(4):completions[k]+=int((current&(old_stage==k)).sum())
                for k in range(3):
                    selected=(current&(old_stage==k)).nonzero().flatten()
                    if len(selected):
                        before=capture(env.base,selected)
                        env.enter(selected,torch.full_like(selected,k+1))
                        if not torch.equal(before,capture(env.base,selected)):raise AssertionError('Evaluation handoff moved physics')
                        entered[k+1]+=len(selected)
                final=current&(old_stage==3);wins|=final
                alive &= ~(failed|timeout|final)
            else:
                wins|=current;alive &= ~(success|failed|timeout)
            if not alive.any():break
        result=dict(kind='full chain without reset' if chain else 'stratified held-out skill starts',
            seed=seed,candidates=scored,successes=int(wins[:scored].sum()),failures=int(failed_ever[:scored].sum()),
            success_rate=float(wins[:scored].float().mean()),object_write_attempts=len(attempted),strict_stage4_palms=not env.side_hold,
            action_mode='training Gaussian noise' if stochastic else 'deterministic mean',
            holding_valid_samples=env.hold_window.required if env.side_hold else 150,
            holding_max_gap_samples=env.hold_window.max_gap if env.side_hold else 0)
        if chain:
            result.update(entered=entered,stage_completions=completions)
        else:
            result['stages']={}
            for k in range(4):
                part=stages==k
                row=dict(candidates=int(part.sum()),successes=int(wins[:scored][part.to(env.device)].sum()),
                         mean_max_progress=float(max_progress[:scored][part.to(env.device)].mean()),groups={})
                for group in (0,1):
                    sub=part&(families==group)
                    if sub.any():row['groups'][group]=dict(candidates=int(sub.sum()),successes=int(wins[:scored][sub.to(env.device)].sum()))
                row['palm_seen_each']=palm_seen[:scored][part.to(env.device)].sum(0).tolist()
                result['stages'][k]=row
    finally:
        unguard(env,original)
        env.restore(saved_physics,ids,saved['stage'])
        if servo is not None:
            servo.restore(ids,saved_servo)
            if not torch.equal(servo.capture(ids),saved_servo):
                raise AssertionError('Evaluation changed the torque servo state')
        for name,value in saved.items():getattr(env,name).copy_(value)
        for name,value in saved_base.items():getattr(env.base,name).copy_(value)
        if saved_hold is not None:
            env.hold_window.load_state_dict(saved_hold)
            for name,value in saved_hold.items():
                restored=getattr(env.hold_window,name)
                if torch.is_tensor(value):
                    if not torch.equal(restored,value):raise AssertionError('Holding window changed during evaluation')
                elif restored!=value:raise AssertionError('Holding cursor changed during evaluation')
        actual=capture(env.base,ids)
        error=float((actual-saved_physics).abs().max())
        if error>5e-5:raise AssertionError(f'Training state restoration error: {error}')
        torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng)
    result['training_state_restore_max_error']=error
    return result,saved_obs
