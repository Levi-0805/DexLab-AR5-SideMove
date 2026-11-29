"""Physical feasibility controls; never used as PPO actions or targets."""
import json
import torch
from ar5.reference.kinematics import smooth
from . import logic


def summary(s):
    names=('pos','clearance','left_gap','com_edge','tilt','speed','spin','bottom_load','finger_count',
           'palm_load','palm_gap','platform_load','body_force','arm_table_force','hand_table_force',
           'xy_drift','height_error','reach','palms','palm_R','hand_orientation_error')
    return {k:s[k].detach().cpu().tolist() for k in names}


@torch.no_grad()
def validate(env,output,sweep=False):
    env.reset(env.seed)
    if sweep and len(env.fixtures)>1:
        rows=[env.fixtures[i%len(env.fixtures)] for i in range(env.num_envs)]
        states={k:torch.tensor([f[k] for f in rows]) for k in ('q','qd','target','box','table','dr')}
        order=[rows[0]['joint_names'].index(name) for name in env.robot.joint_names]
        states['q']=states['q'][:,order];states['qd']=states['qd'][:,order]
        env.restore(states,torch.arange(env.num_envs,device=env.device))
    env.physics(150);env.set_reference()
    initial=env.state();valid=logic.initial_gate(initial,env.stage)
    print('INITIAL',json.dumps(dict(valid=int(valid.sum()),count=env.num_envs,state=summary(initial))),flush=True)
    (output/'initial.json').write_text(json.dumps(dict(valid=valid.tolist(),state=summary(initial)),indent=2)+'\n')
    attempted=[]
    def forbidden(*args,**kwargs):
        attempted.append(True);raise RuntimeError('Box writes/assistance are forbidden after reset')
    for name in ('write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque'):
        setattr(env.box,name,forbidden)
    n=env.num_envs;dev=env.device;command=env.targets.clone();fixed_command=command.clone()
    cases=[env.fixtures[i%len(env.fixtures) if sweep else 0] for i in range(n)]
    right_bias=command.new_tensor([f.get('validation_right_bias_m',.010) for f in cases])
    right_curl=command.new_tensor([f.get('validation_right_curl_rad',0.) for f in cases])
    start_fk=[kin.fk_jac(command[:,i*13:i*13+7])[0] for i,kin in enumerate(env.arms)]
    passed=torch.zeros(n,dtype=torch.bool,device=dev);failed=passed.clone();max_dwell=env.age.clone()
    trace=[];fixtures=[];motion_dwell=torch.zeros_like(env.age);motion_passed=torch.zeros_like(passed)
    max_steps=min(350 if env.stage==3 else 180,env.max_steps)
    for step in range(max_steps):
        t=(step+1)*.02
        if env.stage==3:
            rise=.145*smooth(command.new_full((n,),t/2.0))
            for i,kin in enumerate(env.arms):
                sl=slice(i*13,i*13+7)
                goal=start_fk[i][:,:3,3].clone();goal[:,2]+=rise
                if i==1:goal[:,2]+=right_bias*smooth(command.new_full((n,),t/2.0))
                qgoal,error=kin.solve(command[:,sl],goal,start_fk[i][:,:3,:3],iterations=12,
                                    rotation_weight=command.new_full((n,),.15))
                delta=qgoal-command[:,sl]
                rate=(1.0*.02/delta.abs().clamp_min(1e-9)).amin(-1).clamp_max(1.)
                command[:,sl]+=delta*rate[:,None]
            command[:,22:26]=fixed_command[:,22:26]+right_curl[:,None]*smooth(command.new_full((n,),t/2.0))[:,None]
            command[failed]=fixed_command[failed]
        obs,reward,done,info=env.step(command/env.scale,auto_reset=False)
        s=info['state'];new=info['success']&~passed&valid&~failed
        motion_dwell=torch.where(logic.motion_gate(s,env.stage),motion_dwell+1,0)
        motion_passed|=(motion_dwell>=env.dwell_steps)&valid
        if new.any():
            ids=new.nonzero().flatten();captured=env.capture(ids)
            for j in range(len(ids)):
                fixtures.append(dict(name=f'lift-physical-lane{int(ids[j])}',joint_names=env.robot.joint_names,
                    source_fixture=env.fixtures[int(ids[j])%len(env.fixtures)]['name'],
                    **{k:v[j].tolist() for k,v in captured.items()}))
        passed|=info['success']&valid&~failed;failed|=info['failed']
        max_dwell=torch.maximum(max_dwell,env.dwell)
        row=dict(t=t,success=info['success'].tolist(),dwell=env.dwell.tolist(),
                 terms={k:v.tolist() for k,v in info['terms'].items()},**summary(s));trace.append(row)
        if step%50==0:
            print('PROBE',step,'clearance',s['clearance'].mean().item(),'bottom',s['bottom_load'].mean(0).tolist(),
                  'palm',s['palm_load'].mean(0).tolist(),'passes',int(passed.sum()),flush=True)
        if passed.all():break
    (output/'trace.json').write_text(json.dumps(trace)+'\n')
    torch.save(env.capture(torch.arange(n,device=dev)),output/'final-states.pt')
    (output/'fixtures.json').write_text(json.dumps(dict(origin='native physical lift, real palm/underside contacts, no object assistance',fixtures=fixtures),indent=2)+'\n')
    groups={k:torch.tensor([r['terms'][k] for r in trace]) for k in ('object','grasp','stable')}
    receipt=dict(stage=env.stage,kind='strict bilateral-palm lift feasibility; no teacher actions used in PPO',
        count=n,initial_passes=int(valid.sum()),successes=int(passed.sum()),successful_ids=passed.nonzero().flatten().tolist(),
        physical_motion_passes=int(motion_passed.sum()),full_grip_motion_distinction=True,
        failed=int(failed.sum()),max_dwell=max_dwell.tolist(),fixed_hold_seconds=logic.HOLD_SECONDS[env.stage],
        box_state_or_force_writes=len(attempted),candidates=dict(fixture_names=[f['name'] for f in env.fixtures]),
        reward_groups={k:dict(mean=float(v.mean()),std=float(v.std()),max=float(v.max())) for k,v in groups.items()})
    (output/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('VALIDATION',json.dumps(receipt),flush=True)
    return receipt
