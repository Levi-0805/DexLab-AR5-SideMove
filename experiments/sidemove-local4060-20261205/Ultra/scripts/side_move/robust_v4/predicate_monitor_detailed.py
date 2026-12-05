"""Read-only telemetry around the original evaluator, including exact dwell."""
from pathlib import Path
import json
import torch
import numpy as np


def predicates(s,stage):
    w=s['weight'];b=s['bottom_load'];side=s['side_support_load']
    p={'left_under':b[:,0]>.07*w,'right_under':b[:,1]>(.10 if stage==1 else .07)*w,
       'long_fingers':(s['finger_count']>=1).all(-1),'body_safe':s['body_force']<2.,'arm_table_safe':s['arm_table_force']<2.,'hand_table_safe':s['hand_table_force'].sum(-1)<3.}
    if stage==1:
        p.update(opened=s['natural_open_history'],support_x=(s['support_x'].abs()<.10).all(-1),left_gap=(s['left_gap']>.020)&(s['left_gap']<.065),right_lowering=(s['right_down']>.015)&(s['right_down']<.085),roll=s['roll']>.04,tilt=s['tilt']<.23,edge=(s['com_edge']>.004)&(s['com_edge']<.120),table=s['platform_load']>.10*w,speed=s['speed']<.08,spin=s['spin']<.5,x=s['x_error'].abs()<.045,yaw=s['yaw'].abs()<.18)
    else:
        p.update(under_sum=b.sum(-1)>.60*w,left_side=side[:,0]>.015*w,right_side=side[:,1]>.015*w,clearance=s['clearance']>.035,table=s['platform_load']<.05*w,xy=s['xy_drift']<(.22 if stage==2 else .18),height=s['height_error'].abs()<(.15 if stage==2 else .12),tilt=s['tilt']<(.35 if stage==2 else .40),yaw=s['yaw_error'].abs()<(.60 if stage==2 else .70),speed=s['speed']<.12,spin=s['spin']<(.7 if stage==2 else .8))
    return p


def evaluate(env,bundle,payload,seed,*,chain=True,output=None,stochastic=False):
    from ar5.tasks.side_move.joint.evaluation import evaluate as original_evaluate
    from ar5.tasks.side_move.joint.state import capture
    n=env.num_envs;scored=min(256,n,len(payload['holdout'][0])) if chain else min(n//4,payload['holdout'].shape[1])*4
    alive=torch.arange(n,device=env.device)<scored
    samples=torch.zeros(4,device=env.device,dtype=torch.long);passes={};dwell=torch.zeros(n,4,device=env.device,dtype=torch.long);stays=dwell.clone();seen=torch.zeros_like(dwell,dtype=torch.bool)
    completions=[0]*4;records={};step=[0];old_advance=env.advance;out=Path(output) if output else None
    if out:out.mkdir(parents=True,exist_ok=True)
    def observed(action):
        if hasattr(env,'cartesian_stages'):
            inactive=~alive
            for k in env.cartesian_stages:action[inactive&(env.stage==k)]=0.
        old=env.stage.clone();previous=env.base.targets.clone();r,success,failed,timeout,info=old_advance(action);s=info['state'];condition_frames={}
        for k in range(4):
            mask=alive&(old==k);samples[k]+=mask.sum();stays[:,k]+=mask.long();seen[:,k]|=mask;dwell[:,k]=torch.maximum(dwell[:,k],torch.where(mask,env.base.dwell,0))
            completions[k]+=int((mask&success&~failed).sum())
            if k:
                conditions=predicates(s,k)
                combined=torch.stack(list(conditions.values()),-1).all(-1)
                assert torch.equal(combined[mask],info['gate'][mask]),f'Predicate audit mismatch for stage{k}'
                for name,value in conditions.items():
                    condition_frames[name]=torch.where(old==k,value,condition_frames.get(name,torch.ones_like(value)))
                    if (k,name) not in passes:passes[k,name]=torch.zeros((),device=env.device,dtype=torch.long)
                    passes[k,name].add_((value&mask).sum())
        if out:
            for name,value in condition_frames.items():records.setdefault('predicate_'+name,[]).append(value[:scored].detach().cpu().numpy().copy())
            for name,value in dict(alive=alive,stage=old,dwell=env.base.dwell,success=success,failed=failed,timeout=timeout,clearance=s['clearance'],bottom=s['bottom_load'],side=s['side_support_load'],weight=s['weight'],speed=s['speed'],spin=s['spin'],tilt=s['tilt'],right_down=s['right_down'],left_gap=s['left_gap'],opened=s['natural_open_history'],gate=info['gate'],body_force=s['body_force'],arm_table_force=s['arm_table_force'],hand_table_force=s['hand_table_force'],platform_load=s['platform_load'],finger_count=s['finger_count'],palm_load=s['palm_load'],palm_gap=s['palm_gap'],xy_drift=s['xy_drift'],height_error=s['height_error'],yaw_error=s['yaw_error'],target_jump=(env.base.targets-previous).abs().max(-1).values,action=action).items():records.setdefault(name,[]).append(value[:scored].detach().cpu().numpy().copy())
            winner=(alive&success&~failed&(old==3)).nonzero().flatten()
            if len(winner) and not (out/'first-full-success.pt').exists():torch.save(dict(states=capture(env.base,winner[:1]),step=step[0],joint_names=env.base.robot.joint_names),out/'first-full-success.pt')
        if step[0]%100==0:print('GATE_MONITOR',step[0],'alive',int(alive.sum()),'completed',completions,'maxLiftDwell',int(dwell[:,2].max()),flush=True)
        alive.logical_and_(~(failed|timeout|(success&(old==3 if chain else torch.ones_like(alive)))))
        step[0]+=1
        return r,success,failed,timeout,info
    env.advance=observed
    try:report,obs=original_evaluate(env,bundle,payload,seed,chain=chain,stochastic=stochastic)
    finally:env.advance=old_advance
    report['diagnostics']={str(k):dict(alive_env_steps=int(samples[k]),max_dwell=int(dwell[:,k].max()),mean_stay_steps=float(stays[:,k][seen[:,k]].float().mean()) if seen[:,k].any() else None,conditions={name:float(value/max(1,int(samples[k]))) for (phase,name),value in passes.items() if phase==k}) for k in range(4)}
    if out:
        arrays={k:np.stack(v)for k,v in records.items()};np.savez_compressed(out/'trace.npz',**arrays);(out/'result.json').write_text(json.dumps(report,indent=2))
        persistence={}
        for phase in range(1,4):
            mask=arrays['alive']&(arrays['stage']==phase);entered=mask.any(0);won=(mask&arrays['success']&~arrays['failed']).any(0);names=[name for k,name in passes if k==phase];failures={name:mask&~arrays['predicate_'+name]for name in names};failure_count=sum(value.astype(np.int16)for value in failures.values());episodes=[];sole={name:int((value&(failure_count==1)).sum())for name,value in failures.items()}
            longest={}
            for name,value in failures.items():
                streak=np.zeros(scored,dtype=np.int32);maximum=streak.copy()
                for frame in value:streak=np.where(frame,streak+1,0);maximum=np.maximum(maximum,streak)
                longest[name]=maximum
            for case in np.flatnonzero(entered&~won):
                duration=int(mask[:,case].sum());ranked=sorted([dict(predicate=name,failed_steps=int(value[:,case].sum()),failure_fraction=float(value[:,case].sum()/max(1,duration)),longest_failure_streak=int(longest[name][case]))for name,value in failures.items()],key=lambda row:row['failed_steps'],reverse=True)
                episodes.append(dict(case=int(case),duration_steps=duration,max_dwell=int(arrays['dwell'][:,case][mask[:,case]].max()),worst_conditions=ranked[:5]))
            persistence[str(phase)]=dict(entered=int(entered.sum()),completed=int(won.sum()),sole_condition_failed_env_steps=sole,unfinished_episodes=episodes)
        (out/'persistent-failures.json').write_text(json.dumps(persistence,indent=2))
    return report,obs
