"""Collect certified predecessor endpoints and preserve seed provenance groups."""
import hashlib
import json
from pathlib import Path
import torch
from .env import JointEnv
from .state import pack,unpack,capture,STATE_DIM
from .probes import ProbeBundle


@torch.no_grad()
def probe_check(config,output,num_envs=128,device='cuda:0',seed=20661115):
    """Compare observations with original probe classes at identical physics."""
    from ..stage2_probe.env import Stage2Env
    from ..lift_probe.env import LiftEnv
    seeds,_=read_inputs(config);e=JointEnv(num_envs,device,seed)
    models=ProbeBundle(e,config['probe_checkpoints']);ids=torch.arange(num_envs,device=device)
    results=[]
    for k in range(4):
        e.restore(seeds[k][:num_envs],ids,torch.full_like(ids,k))
        facade=(Stage2Env.__new__(Stage2Env) if k==1 else LiftEnv.__new__(LiftEnv) if k>=2 else e.base)
        if k:
            facade.__dict__=e.base.__dict__.copy()
            facade.max_steps=int(e.max_steps[k]);facade.levers=e.levers[k]
            if k==1:facade.opened=e.opened;facade.initial_right_z=e.initial_right_z
            else:
                facade.stage=k+1;facade.start_pos=e.start_pos;facade.goal_pos=e.goal_pos;facade.start_yaw=e.start_yaw
                facade.dwell_steps=int(e.dwell_required[k])
        legacy=facade.observation();joint=e.observation(probe=True)[k]
        error=float((legacy-joint).abs().max())
        if error>2e-5:raise AssertionError(f'Stage {k+1} legacy observation mismatch {error}')
        alive=torch.ones(num_envs,dtype=torch.bool,device=device);successes=torch.zeros_like(alive);failures=successes.clone()
        original,attempted=guards(e)
        for _ in range(int(e.max_steps[k])):
            a=models.act(e);a[~alive]=e.base.targets[~alive]/e.scale[e.stage[~alive]]
            _,success,failed,timeout,_=e.advance(a)
            successes|=alive&success&~failed;failures|=alive&failed;alive &= ~(success|failed|timeout)
            if not alive.any():break
        unguard(e,original)
        row=dict(stage=k+1,observation_max_error=error,successes=int(successes.sum()),failures=int(failures.sum()),
                 candidates=num_envs,object_write_attempts=len(attempted))
        results.append(row);print('PROBE CHECK',json.dumps(row),flush=True)
    Path(output).mkdir(parents=True,exist_ok=True)
    (Path(output)/'probe-compatibility.json').write_text(json.dumps(results,indent=2)+'\n')


def read_inputs(config):
    def states(path):
        payload=torch.load(path,map_location='cpu',weights_only=False)
        if not payload.get('validated'):raise ValueError(f'Unqualified input: {path}')
        return pack(payload['states'])
    return [states(path) for path in config['seed_banks']], [states(path) for path in config['holdout_banks']]


def guards(env):
    attempted=[]
    def forbid(*args,**kwargs):
        attempted.append(True);raise RuntimeError('Object writes forbidden after initial restore')
    names=('write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque')
    original={name:getattr(env.base.box,name) for name in names}
    for name in names:setattr(env.base.box,name,forbid)
    return original,attempted


def unguard(env,original):
    for name,method in original.items():setattr(env.base.box,name,method)


@torch.no_grad()
def probe_chain(config,output,num_envs=256,device='cuda:0',seed=20661115):
    seeds,_=read_inputs(config);e=JointEnv(num_envs,device,seed)
    models=ProbeBundle(e,config['probe_checkpoints'])
    ids=torch.arange(num_envs,device=device)
    e.restore(seeds[0][:num_envs],ids,torch.zeros_like(ids))
    original,attempted=guards(e)
    alive=torch.ones(num_envs,dtype=torch.bool,device=device)
    entered=torch.zeros(4,dtype=torch.long);entered[0]=num_envs
    wins=torch.zeros(4,dtype=torch.long);failures=torch.zeros(4,dtype=torch.long);timeouts=failures.clone()
    handoffs=0
    for step in range(1800):
        before=e.stage.clone();s=e.state();actions=models.act(e,s)
        actions[~alive]=e.base.targets[~alive]/e.scale[e.stage[~alive]]
        _,success,failed,timeout,info=e.advance(actions)
        new=alive&success&~failed
        for k in range(4):
            wins[k]+=int((new&(before==k)).sum())
            failures[k]+=int((alive&failed&(before==k)).sum())
            timeouts[k]+=int((alive&timeout&~success&(before==k)).sum())
        for k in range(3):
            selected=(new&(before==k)).nonzero().flatten()
            if len(selected):
                physical=capture(e.base,selected)
                e.enter(selected,torch.full_like(selected,k+1))
                assert torch.equal(physical,capture(e.base,selected)),'A handoff changed the physical state'
                entered[k+1]+=len(selected);handoffs+=len(selected)
        alive &= ~(failed|timeout|(new&(before==3)))
        if step%100==0:print('PROBE CHAIN',step,'wins',wins.tolist(),'alive',int(alive.sum()),flush=True)
        if not alive.any():break
    unguard(e,original)
    receipt=dict(kind='Frozen probe chain, not the new joint policy',candidates=num_envs,entered=entered.tolist(),
        successes=wins.tolist(),failures=failures.tolist(),timeouts=timeouts.tolist(),
        full_chain_successes=int(wins[-1]),physical_handoffs=handoffs,object_write_attempts=len(attempted),
        strict_stage4_palms=True,probe_sources=models.receipts)
    Path(output).mkdir(parents=True,exist_ok=True)
    (Path(output)/'probe-chain.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('PROBE CHAIN RESULT',json.dumps(receipt),flush=True)


@torch.no_grad()
def build(config,output,num_envs=1024,size=8192,device='cuda:0',seed=20761115):
    if size<8192:raise ValueError('At least 8192 seed states per skill are required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    inputs,heldout=read_inputs(config)
    e=JointEnv(num_envs,device,seed);models=ProbeBundle(e,config['probe_checkpoints'])
    ids=torch.arange(num_envs,device=device)
    # A separately randomized global holdout is never taken from the training
    # global bank. Other generated probe families reserve unused bank slots.
    fresh=e.base.make_seeds(num_envs,seed+100000)
    e.restore(pack(fresh),ids,torch.zeros_like(ids))
    e.base.physics(60);e.enter(ids,torch.zeros_like(ids))
    initial=e.state()
    valid=(initial['platform_load']>.5*initial['weight'])&(initial['speed']<.08)&(initial['spin']<.5)
    valid &= (initial['body_force']<1.)&(initial['arm_table_force']<1.)&(initial['hand_table_force'].sum(-1)<1.)
    heldout[0]=capture(e.base,valid.nonzero().flatten())
    if len(heldout[0])<min(512,num_envs):raise RuntimeError('Insufficient fresh global validation states')
    def collect(stage,pool,required,label):
        chunks=[];count=attempted=offset=0;batches=[]
        while count<required:
            take=torch.arange(num_envs)%len(pool)
            take=(take+offset)%len(pool);offset+=num_envs
            e.restore(pool[take],ids,torch.full_like(ids,stage))
            alive=torch.ones(num_envs,dtype=torch.bool,device=device)
            original,attempts=guards(e)
            successes=failed_count=0
            for _ in range(int(e.max_steps[stage])):
                actions=models.act(e)
                actions[~alive]=e.base.targets[~alive]/e.scale[e.stage[~alive]]
                _,success,failed,timeout,info=e.advance(actions)
                new=alive&success&~failed
                selected=new.nonzero().flatten()
                if len(selected):
                    assert (e.base.dwell[selected]>=e.dwell_required[stage]).all()
                    selected=selected[:required-count]
                    chunks.append(capture(e.base,selected));count+=len(selected);successes+=len(selected)
                failed_count+=int((alive&failed).sum())
                alive &= ~(success|failed|timeout)
                if not alive.any() or count>=required:break
            unguard(e,original);assert not attempts
            attempted+=num_envs
            batches.append(dict(candidates=num_envs,captured=successes,failures=failed_count))
            receipt=dict(label=label,stage=stage+1,captured=count,required=required,attempted=attempted,batches=batches)
            (output/f'{label}-progress.json').write_text(json.dumps(receipt,indent=2)+'\n')
            print('BOOTSTRAP',label,count,'/',required,flush=True)
            if attempted>required*12:raise RuntimeError(f'Predecessor collection failed: {receipt}')
        return torch.cat(chunks)[:required],receipt
    # Keep half generated bridge states for the initially unfamiliar Stage2
    # and strict-palm Stage4 tasks. The other half are genuine predecessor ends.
    half=size//2;nhold=min(512,num_envs)
    actual1,r1=collect(0,inputs[0],half,'stage1-terminals')
    actual1hold,r1h=collect(0,heldout[0],nhold,'stage1-terminal-holdout')
    actual3,r3=collect(2,inputs[2],size-half,'stage3-terminals')
    actual3hold,r3h=collect(2,heldout[2],nhold,'stage3-terminal-holdout')
    seeds=torch.stack((inputs[0][:size],torch.cat((inputs[1][:half],actual1)),
                       inputs[2][:size],torch.cat((inputs[3][:half],actual3))))
    groups=torch.zeros(4,size,dtype=torch.long);groups[1,half:]=1;groups[2]=1;groups[3,half:]=1
    evaluation=torch.stack((heldout[0][:nhold],torch.cat((inputs[1][half:half+nhold//2],actual1hold[:nhold-nhold//2])),
        heldout[2][:nhold],torch.cat((inputs[3][half:half+nhold//2],actual3hold[:nhold-nhold//2]))))
    eval_groups=torch.zeros(4,nhold,dtype=torch.long);eval_groups[1,nhold//2:]=1;eval_groups[2]=1;eval_groups[3,nhold//2:]=1
    receipts=[r1,r1h,r3,r3h]
    payload=dict(recipe='sidemove-joint-lhtb-v1',validated=True,seeds=seeds,groups=groups,
        holdout=evaluation,holdout_groups=eval_groups,joint_names=e.base.robot.joint_names,
        provenance=dict(probe_sources=models.receipts,collections=receipts,
            source_bank_sha256=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in config['seed_banks']],
            stage4_success='Original strict bilateral palm gate, fixed 3 seconds',
            state_edits='None after capture; no table/box relocation, target retargeting or velocity zeroing',
            groups={'0':'validated generated probe reset','1':'measured successful predecessor terminal'}))
    temp=output/'banks.tmp';torch.save(payload,temp);temp.replace(output/'banks.pt')
    receipt=dict(recipe=payload['recipe'],validated=True,states_per_stage=size,holdouts_per_stage=nhold,
        group_counts=[[int((groups[k]==g).sum()) for g in (0,1)] for k in range(4)],
        bank_sha256=hashlib.sha256((output/'banks.pt').read_bytes()).hexdigest(),**payload['provenance'])
    (output/'banks.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('BANK COMPLETE',json.dumps(receipt),flush=True)
