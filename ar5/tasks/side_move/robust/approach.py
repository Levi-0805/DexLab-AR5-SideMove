"""Execute a measured fixed-home approach in free physics before PPO starts."""
import copy,math
import torch
from ..joint.state import unpack,pack


def _native_kin(base,side):
    kin=copy.copy(base.arms[side]);kin.lower=base.servo.low[side*7:(side+1)*7]+.01
    kin.upper=base.servo.high[side*7:(side+1)*7]-.01
    return kin


def quaternion_blend(start,end,fraction):
    end=torch.where(((start*end).sum(-1)<0)[:,None],-end,end)
    result=torch.lerp(start,end,fraction)
    return result/result.norm(dim=-1,keepdim=True).clamp_min(1e-8)


def _solve(kin,seed,position,rotation,rotation_weight=0.):
    # The waiting pose has no contact-orientation constraint. Enforcing the
    # receiver's final palm rotation here drives J5 into its upper stop.
    q,error=kin.solve(seed,position,rotation,iterations=120,rotation_weight=seed.new_full((len(seed),),rotation_weight))
    margin=torch.minimum(q-kin.lower,kin.upper-q).amin(-1)
    actual,_=kin.fk_jac(q)
    rotation_ok=(actual[:,:3,:3]-rotation).square().sum((1,2)).sqrt()<.02 if rotation_weight else True
    return q,(error<.002)&(margin>.015)&rotation_ok


def approach(env,proposed,canonical):
    """Restore box+fixed home once; object writes are then prohibited.

    The returned state is physically executed. Planning rejection remains in
    the domain ledger, never silently replaced by a teleported pregrasp.
    """
    from ..joint.bootstrap import guards,unguard
    from isaaclab.utils.math import quat_from_matrix,matrix_from_quat
    b=env.base;n=len(proposed);device=env.device;ids=torch.arange(n,device=device)
    desired=unpack(proposed.to(device));home={k:v.clone() for k,v in desired.items()}
    canonical=unpack(canonical[None].to(device));valid=torch.ones(n,dtype=torch.bool,device=device)
    above=desired['q'].clone();home_q=desired['q'].clone();planning={}
    for side in range(2):
        kin=_native_kin(b,side);joints=b.arm_ids[side*7:(side+1)*7]
        seed=canonical['q'][:,joints];T,_=kin.fk_jac(seed)
        position=T[:,:3,3].clone();position[:,2]=.95
        position[:,1]+=.05 if side==0 else 0.
        q,ok=_solve(kin,seed,position,T[:,:3,:3])
        planning[f'home_{side}']=int(ok.sum())
        home_q[:,joints]=q.expand(n,-1);valid &= ok.expand(n)
        end=desired['q'][:,joints];end_T,_=kin.fk_jac(end)
        q=end.clone();ok=torch.zeros(n,dtype=torch.bool,device=device)
        # Rotate into the final contact orientation while still outside the
        # box; a shorter vertical offset is a reachable receiver fallback.
        for height,outward in [(.04,.08),(0.,.08),(0.,.04)]:
            position=end_T[:,:3,3].clone();position[:,2]+=height
            position[:,1]+=outward if side==0 else -outward
            candidate,accepted=_solve(kin,end,position,end_T[:,:3,:3],rotation_weight=.4)
            choose=accepted&~ok;q[choose]=candidate[choose];ok|=accepted
        planning[f'above_{side}']=int(ok.sum())
        above[:,joints]=q;valid &= ok
    # A fixed native pregrasp shape avoids extending straight fingertips into
    # the table. Joint-zero is not an open, table-safe B06 hand configuration.
    hand_ids=torch.tensor(b.hand_ids,device=device);hand_columns=torch.tensor(b.hand_columns,device=device)
    open_hand=canonical['q'][0,hand_ids]
    home_q[:,hand_ids]=open_hand
    for mimic in b.mimics:
        child=b.robot.joint_names.index(mimic['name']);parent=b.robot.joint_names.index(mimic['parent'])
        home_q[:,child]=home_q[:,parent]*mimic['mult']+mimic['offset']
    home['q']=home_q;home['qd'].zero_();home['target']=home_q[:,b.ids].clone()
    env.restore(pack(home).cpu(),ids,torch.zeros(n,dtype=torch.long,device=device))
    initial=desired['box'][:,:3].clone();old,attempted=guards(env)
    collision=torch.zeros_like(valid);motion=torch.zeros_like(valid);phase_motion=[]
    try:
        waypoints=[above[:,b.ids].clone(),desired['target'].clone()]
        waypoints[0][:,hand_columns]=open_hand
        start=home['target']
        for target in waypoints:
            kins=[_native_kin(b,side)for side in range(2)]
            columns=[b.arm_columns[side*7:(side+1)*7]for side in range(2)]
            start_poses=[kin.fk_jac(start[:,col])[0]for kin,col in zip(kins,columns)]
            end_poses=[kin.fk_jac(target[:,col])[0]for kin,col in zip(kins,columns)]
            qs=[start[:,col].clone()for col in columns]
            distance=max(float((end[:,:3,3]-begin[:,:3,3]).norm(dim=-1).max())for begin,end in zip(start_poses,end_poses))
            # Plan short Cartesian segments first, then execute them through
            # native PD. Subdividing the path avoids a long joint-space arc
            # through the box without solving IK on every physics step.
            previous=start.clone()
            knots=16
            for knot in range(1,knots+1):
                u=knot/knots
                command=start+(target-start)*u
                for side,(kin,col,begin,end)in enumerate(zip(kins,columns,start_poses,end_poses)):
                    position=torch.lerp(begin[:,:3,3],end[:,:3,3],u)
                    rotation=matrix_from_quat(quaternion_blend(quat_from_matrix(begin[:,:3,:3]),quat_from_matrix(end[:,:3,:3]),u))
                    q,error=kin.solve(qs[side],position,rotation,iterations=24,rotation_weight=position.new_full((n,),.4))
                    qs[side]=q
                    command[:,col]=q
                    actual_pose,_=kin.fk_jac(q)
                    valid &= (error<.005)&((actual_pose[:,:3,:3]-rotation).norm(dim=(1,2))<.05)
                steps=max(4,int(math.ceil(float((command-previous).abs().max())/(.5*.02))),int(math.ceil(distance/knots/(.06*.02))))
                for tick in range(1,steps+1):
                    t=tick/steps;t=t*t*t*(10+t*(-15+6*t))
                    b.targets=previous+(command-previous)*t;b.physics();s=env.state()
                    collision |= (s['body_force'][:n]>=2)|(s['arm_table_force'][:n]>=2)|(s['hand_table_force'][:n].sum(-1)>=3)
                    motion |= (s['pos'][:n]-initial).norm(dim=-1)>=.005
                    valid &= ~collision&~motion
                previous=command
            # Match the native pregrasp motor target, including its load error.
            # A short final blend removes IK null-space differences physically.
            steps=max(10,int(math.ceil(float((target-previous).abs().max())/(.3*.02))))
            for tick in range(1,steps+1):
                t=tick/steps;t=t*t*t*(10+t*(-15+6*t))
                b.targets=previous+(target-previous)*t;b.physics();s=env.state()
                collision |= (s['body_force'][:n]>=2)|(s['arm_table_force'][:n]>=2)|(s['hand_table_force'][:n].sum(-1)>=3)
                motion |= (s['pos'][:n]-initial).norm(dim=-1)>=.005
                valid &= ~collision&~motion
            start=target
            phase_motion.append((env.state()['pos'][:n]-initial).tolist())
    finally:unguard(env,old)
    assert not attempted,'Approach wrote the object state'
    actual=b.robot.data.joint_pos[ids][:,b.arm_ids]
    target=b.targets[ids][:,b.arm_columns]
    valid &= (actual-target).abs().amax(-1)<.08
    print('APPROACH_DIAGNOSTIC',dict(planning,collision=int(collision.sum()),box_motion=int(motion.sum()),phase_max_box_motion=[max(sum(x*x for x in delta)**.5 for delta in phase)for phase in phase_motion],track_error=float((actual-target).abs().max()),passed=int(valid.sum())),flush=True)
    return valid.cpu()
