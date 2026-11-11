"""Event-aware vector SMDP collection, native evaluation, and private TSC updates."""
import hashlib
import json
from pathlib import Path
import signal
import time
import torch
from ar5 import ROOT
from ..joint.env import JointEnv
from ..joint.bank import ResetBank
from ..joint.runner import load_banks,atomic_json,save
from ..joint.state import capture
from .bbc import FrozenBBC,views
from .env import HybridEnv
from .dqn import Agent,Replay


def setup(cfg,n,device):
    for file,key in (('bbc_path','bbc_sha256'),('bank_path','bank_sha256')):
        if hashlib.sha256(Path(cfg[file]).read_bytes()).hexdigest()!=cfg[key]:raise ValueError(file+' checksum mismatch')
    payload,_=load_banks(cfg['bank_path'])
    banks=ResetBank(payload['seeds'],payload['groups'],seed=cfg['seed'])
    env=JointEnv(n,device,cfg['seed'],banks,holding_ready=payload['holding_ready'])
    if env.base.robot.joint_names!=payload['joint_names']:raise ValueError('Joint order mismatch')
    bbc=FrozenBBC(env,cfg['bbc_path']);h=HybridEnv(env,bbc,cfg['seed'])
    h.reset()
    return h,payload


@torch.no_grad()
def evaluate(h,payload,agent=None,rule=False,count=64,decision_ticks=10):
    """Distinct held-out global starts; no reset, state restore, or hidden router.

    Reuses training rows but restores full physical AND task/scheduler/RNG state.
    Training's in-flight SMDP records therefore continue from exactly that state.
    """
    e=h.env;n=h.n;dev=h.device;ids=torch.arange(n,device=dev)
    physical=capture(e.base,ids)
    estate={k:v.clone() for k,v in vars(e).items() if torch.is_tensor(v)}
    bstate={k:getattr(e.base,k).clone() for k in ('age','dwell','had_push','had_receive','actions')}
    hstate={k:v.clone() for k,v in vars(h).items() if torch.is_tensor(v)}
    window=e.hold_window.state_dict();rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all()
    oldcollect=getattr(h,'collect_online',True);h.collect_online=False
    count=min(count,n)
    if count>len(payload['holdout'][0]):raise ValueError('Evaluation count exceeds distinct held-out starts')
    states=payload['holdout'][0,torch.arange(n)%count]
    e.restore(states,ids,torch.zeros(n,dtype=torch.long,device=dev))
    h.skill.fill_(-1);h.command_velocity.zero_();h.switch_age.zero_()
    h.age.zero_();h.origin.zero_();h.best.zero_()
    h.best[:,0]=h.scores(e.state())
    active=torch.arange(n,device=dev)<count;won=torch.zeros_like(active)
    failed=torch.zeros_like(active);due=torch.ones_like(active);remaining=torch.zeros_like(h.age)
    # During uninterrupted evaluation prohibit all object-state assistance.
    box=e.base.box;names=('write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque')
    originals={k:getattr(box,k) for k in names};writes=[0]
    def forbidden(*args,**kwargs):writes[0]+=1;raise RuntimeError('Object assistance during TSC evaluation')
    for k in names:setattr(box,k,forbidden)
    switch_count=torch.zeros(n,device=dev);vel=[];acc=[];contactloss=[];completions=torch.zeros(4,dtype=torch.long)
    direct_error=0.
    try:
        for tick in range(1800):
            choose=due.nonzero().flatten()
            if len(choose):
                if rule:
                    skills=e.stage[choose]
                else:
                    skills=agent.act(h.observation()[choose])
                changes=h.select(choose,skills);switch_count[choose]+=changes.float()
                remaining[choose]=decision_ticks
            obs,reward,done,info=h.tick();remaining-=1
            direct_error=max(direct_error,float(info['direct_command_max_error'].max()))
            selected=active.clone()
            if selected.any():
                vel.append(h.command_velocity[selected].abs().flatten().cpu())
                acc.append(info['acceleration'][selected].abs().flatten().cpu())
                s=info['state'];need=selected&(info['phase']>=2)
                if need.any():contactloss.append((s['bottom_load'][need]<.07*s['weight'][need,None]).any(-1).float().cpu())
            for k in range(4):completions[k]+=int((active&(info['phase']==k)&(info['milestone']|info['final'])).sum())
            won|=active&info['final'];failed|=active&done&~info['final'];active&=~done
            due=(remaining<=0)|info['milestone']
            if not active.any():break
        result=dict(kind='rule BBC baseline' if rule else 'learned TSC',candidates=count,successes=int(won.sum()),
            failures=int(failed.sum()),timeouts=int(active.sum()),full_chain_rate=float(won.sum()/count),
            stage_completions=completions.tolist(),control_ticks=tick+1,object_write_attempts=writes[0],
            direct_switch=True,continuous_action_parameters=0,direct_command_max_error_rad=direct_error,
            mean_switches=float(switch_count[:count].mean()),
            command_velocity_p95=float(torch.quantile(torch.cat(vel),.95)),
            command_acceleration_p95=float(torch.quantile(torch.cat(acc),.95)),
            bilateral_under_contact_loss=float(torch.cat(contactloss).mean()) if contactloss else None)
    finally:
        for k,v in originals.items():setattr(box,k,v)
        e.restore(physical,ids,estate['stage'])
        for k,v in estate.items():setattr(e,k,v)
        for k,v in bstate.items():setattr(e.base,k,v)
        e.hold_window.load_state_dict(window)
        for k,v in hstate.items():setattr(h,k,v)
        h.collect_online=oldcollect
        torch.set_rng_state(rng);torch.cuda.set_rng_state_all(crng)
    error=float((capture(e.base,ids)-physical).abs().max())
    if error>2e-6:raise AssertionError('Evaluation changed training physical state')
    result['training_state_restore_max_error']=error
    return result


def run(args,cfg):
    if args.mode=='train' and (args.output/'latest.pt').exists() and not args.checkpoint:
        raise ValueError('Existing run: pass its --checkpoint or choose a new output directory')
    if args.mode=='check':cfg={**cfg,'warmup_decisions':256,'replay_capacity':8192,'batch_size':256}
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    if args.mode=='train' and torch.cuda.mem_get_info()[0]/2**30<cfg['min_free_gpu_gb']:
        raise RuntimeError('Insufficient free GPU memory; no other process will be stopped')
    n=args.num_envs or cfg['num_envs'];h,payload=setup(cfg,n,args.device)
    e=h.env;agent=Agent(h.observation_dim,args.device,cfg);initial=h.bbc.fingerprint()
    ids=torch.arange(n,device=e.device);before=capture(e.base,ids)
    e.enter(ids,e.stage.clone())
    handoff_error=float((capture(e.base,ids)-before).abs().max())
    if handoff_error!=0:raise AssertionError('Milestone bookkeeping changed physical state')
    native=e.observation();v=views(e)
    selected=v[torch.arange(n,device=e.device),e.stage]
    view_error=float((native-selected).abs().max())
    if view_error>2e-6:raise AssertionError('On-phase BBC view mismatch: '+str(view_error))
    # Compare the actual native bundle action with independently selected views.
    mean=h.bbc.bundle.act(native,e.noise_factor(),True)[0]*e.scale[e.stage]
    physical=h.bbc.targets(e,e.stage)
    action_error=float((mean.clamp(e.base.limits[:,0],e.base.limits[:,1])-physical).abs().max())
    if action_error>2e-6:raise AssertionError('Frozen BBC action mismatch')
    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT/'ar5').rglob('*.py'))+[ROOT/'scripts/side_move/hybrid.py']}
    manifest=dict(recipe=cfg['recipe'],config=cfg,num_envs=n,gpu=torch.cuda.get_device_name(),
        source_sha256=source,bbc_sha256=h.bbc.sha256,bbc_fingerprint=initial,
        native_bbc_view_max_error=view_error,native_bbc_action_max_error=action_error,
        milestone_physical_write_max_error=handoff_error,
        bbc_frozen=all(not p.requires_grad for p in h.bbc.bundle.parameters()),
        tsc_random_initialization=not bool(args.checkpoint),bbc_noise=False,
        rule_scheduler_used_for_training=False,task_observation_dim=h.observation_dim,
        algorithm='Double DQN',q_outputs=4,tsc_optimizers=1,transition_module=False,continuous_action_parameters=0,
        reference='Double DQN 1509.06461; PA-MDP cb7254b reviewed as action-space context')
    atomic_json(args.output/'manifest.json',manifest)
    start_tick=0;decisions=0
    if args.checkpoint:
        c=torch.load(args.checkpoint,map_location=args.device,weights_only=False)
        if c['manifest']['config']!=cfg or c['manifest']['source_sha256']!=source:raise ValueError('Resume config/source differs')
        agent.load_state_dict(c['agent']);start_tick=c['tick'];decisions=c['decisions']
        h.online=[list(x) for x in c['online']]
        h.episodes=c['episodes'].cpu();h.wins=c['wins'].cpu()
        torch.set_rng_state(c['rng'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in c['cuda_rng']])
        # Learner resume deliberately starts fresh physical episodes and replay.
    if args.mode=='baseline':
        result=evaluate(h,payload,rule=True,decision_ticks=cfg['decision_ticks'])
        atomic_json(args.output/'baseline.json',result);print('HYBRID BASELINE',json.dumps(result),flush=True);return
    if args.mode=='evaluate':
        if not args.checkpoint:raise ValueError('A trained TSC checkpoint is required')
        result=evaluate(h,payload,agent=agent,decision_ticks=cfg['decision_ticks']);atomic_json(args.output/'evaluation.json',result)
        print('HYBRID EVALUATION',json.dumps(result),flush=True);return
    replay=Replay(cfg['replay_capacity'],h.observation_dim,args.device)
    obs=h.observation();pending=obs.clone()
    skills=torch.zeros(n,dtype=torch.long,device=args.device)
    returns=torch.zeros(n,device=args.device);duration=skills.clone();remaining=skills.clone()
    gamma=cfg['gamma_per_decision']**(1/cfg['decision_ticks'])
    stopping=[False]
    def stop(*unused):stopping[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    limit=args.control_steps or (50 if args.mode=='check' else cfg['control_steps'])
    total=time.monotonic();last=total;stats={};selections=torch.zeros(4,dtype=torch.long,device=args.device)
    weighted={};reward_second={};reward_count=0;direct_error=0.
    phase_terms={};phase_second={};phase_count=torch.zeros(4,device=args.device)
    def checkpoint(tick):
        fingerprint=h.bbc.fingerprint()
        if fingerprint!=initial:raise AssertionError('BBC changed during TSC training')
        save(args.output/'latest.pt',dict(recipe=cfg['recipe'],manifest=manifest,agent=agent.state_dict(),
            tick=tick,decisions=decisions,online=h.online,episodes=h.episodes,wins=h.wins,
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),bbc_unchanged=True,
            resume_contract='Exact learner/optimizers; fresh simulator episodes and replay on restart'))
    if not (args.output/'initial.pt').exists():
        save(args.output/'initial.pt',dict(manifest=manifest,agent=agent.state_dict(),tick=start_tick,decisions=decisions,
            online=h.online,episodes=h.episodes,wins=h.wins,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    if start_tick>=limit:return
    for tick in range(start_tick,limit):
        ids=(remaining<=0).nonzero().flatten()
        if len(ids):
            progress=min(1.,decisions/cfg['epsilon_decisions'])
            epsilon=cfg['epsilon_start']+(cfg['epsilon_end']-cfg['epsilon_start'])*progress
            with torch.no_grad():k=agent.act(obs[ids],epsilon)
            pending[ids]=obs[ids];skills[ids]=k
            h.select(ids,k)
            remaining[ids]=cfg['decision_ticks'];returns[ids]=0;duration[ids]=0
            selections+=torch.bincount(k,minlength=4);decisions+=len(ids)
        with torch.no_grad():next_obs,reward,done,info=h.tick()
        direct_error=max(direct_error,float(info['direct_command_max_error'].max()))
        if direct_error>2e-6:raise AssertionError('BBC physical target was changed beyond unit-conversion roundoff')
        returns+=gamma**duration*reward;duration+=1;remaining-=1
        end=(remaining<=0)|info['milestone']|done
        ix=end.nonzero().flatten()
        if len(ix):
            replay.add(pending[ix],skills[ix],returns[ix],next_obs[ix],gamma**duration[ix],done[ix])
            remaining[ix]=0
        # Preserve terminal observations in replay before any physical reset.
        ended=done.nonzero().flatten()
        if len(ended):h.record(ended,info['final'][ended]);h.reset(ids=ended);next_obs=h.observation()
        obs=next_obs
        for key,value in info['terms'].items():
            weighted[key]=weighted.get(key,0.)+float(value.sum())
            reward_second[key]=reward_second.get(key,0.)+float(value.square().sum())
            phase_terms[key]=phase_terms.get(key,torch.zeros(4,device=args.device)).scatter_add_(0,info['phase'],value)
            phase_second[key]=phase_second.get(key,torch.zeros(4,device=args.device)).scatter_add_(0,info['phase'],value.square())
        phase_count+=torch.bincount(info['phase'],minlength=4)
        reward_count+=n
        if replay.count>=cfg['warmup_decisions'] and tick%cfg['decision_ticks']==0:
            for _ in range(cfg['gradient_steps']):stats=agent.update(replay.sample(cfg['batch_size']))
        if (tick+1)%cfg['log_every']==0 or args.mode=='check' and tick==limit-1:
            now=time.monotonic();row=dict(tick=tick+1,decisions=decisions,replay_size=replay.count,updates=agent.updates,
                elapsed=now-total,control_fps=(tick+1-start_tick)*n/(now-total),epsilon=epsilon,
                episodes_by_origin=h.episodes.tolist(),wins_by_origin=h.wins.tolist(),
                success_by_origin=(h.wins/h.episodes.clamp_min(1)).tolist(),milestones=h.milestones.tolist(),
                selected_skills=selections.tolist(),gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20,
                direct_command_max_error_rad=direct_error,
                reward_mean={k:v/reward_count for k,v in weighted.items()},
                reward_std={k:max(0,reward_second[k]/reward_count-(v/reward_count)**2)**.5 for k,v in weighted.items()},**stats)
            row['reward_mean_by_phase']={k:(v/phase_count.clamp_min(1)).tolist() for k,v in phase_terms.items()}
            row['reward_std_by_phase']={k:((phase_second[k]/phase_count.clamp_min(1)-(v/phase_count.clamp_min(1)).square()).clamp_min(0).sqrt()).tolist() for k,v in phase_terms.items()}
            with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            atomic_json(args.output/'status.json',row);print('HYBRID TRAIN',json.dumps(row),flush=True)
            weighted={};reward_second={};reward_count=0;last=now
            phase_terms={};phase_second={};phase_count.zero_()
        if (tick+1)%cfg['save_every']==0:checkpoint(tick+1)
        if args.mode=='train' and (tick+1)%cfg['eval_every']==0:
            checkpoint(tick+1)
            result=evaluate(h,payload,agent=agent,count=cfg['eval_envs'],decision_ticks=cfg['decision_ticks'])
            atomic_json(args.output/f'eval-{tick+1}.json',result);print('HYBRID EVAL',json.dumps(result),flush=True)
            obs=h.observation()
        if stopping[0]:break
    checkpoint(tick+1)
    if args.mode=='check':
        atomic_json(args.output/'check.json',dict(**manifest,actual_tsc_updates=agent.updates,
            bbc_unchanged=h.bbc.fingerprint()==initial,finite=bool(torch.isfinite(obs).all()),
            replay_entries=replay.count,all_four_skills_available=True,direct_command_max_error_rad=direct_error))
