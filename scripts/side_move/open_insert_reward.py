"""Reconstruct the native Open/Insert dense objective from predicted physics."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def force_features(s, weight):
    import torch
    # The 14-channel state records underside loads but omits total left upward force.
    loads = s[:,[107,108,111,112,113,114,117,118]] / weight[:,None]
    return torch.cat((torch.ones_like(weight[:,None]),loads.clamp(0,5)),dim=-1)


def reconstruct(frame, adapter, arms, coefficients, previous_open, action, true_force=None):
    import torch
    from ar5.tasks.side_move.joint.supermimic.adapter import matrix6, straight_gate
    from ar5.tasks.side_move.stage1_probe.logic import FINGER_LEVER
    from ar5.tasks.side_move.stage2_probe import logic
    s, c = frame['s'], frame['c']
    q, qd = s[:,adapter.ids], s[:,46+adapter.ids]
    poses, speeds = [], []
    for i,kin in enumerate(arms):
        sl=slice(13*i,13*i+7)
        T,J=kin.fk_jac(q[:,sl])
        twist=(J@qd[:,sl,None]).squeeze(-1)
        speeds.append(torch.cat((twist[:,:3],FINGER_LEVER*twist[:,3:]),-1).norm(dim=-1))
        poses.append(T)
    poses=torch.stack(poses,1)
    pos=s[:,92:95]
    rot=matrix6(s[:,95:101])
    height=c[:,2]+.10
    gap=(pos[:,2]+.32*rot[:,2,1]-.0625*rot[:,2,2])-height
    _,_,reach,angles=logic.geometry(pos,rot,poses[:,:,:3,3],poses[:,:,:3,:3],gap)
    weight=c[:,7]*9.81
    upward=weight*(force_features(s,weight)@coefficients).clamp_min(0) if true_force is None else true_force
    right_down=frame['ref'][:,7]-poses[:,1,2,3]
    roll=torch.atan2(rot[:,2,1],rot[:,2,2])
    # Physical predicates have their native hard forward values. Use smooth
    # margin derivatives in imagination. The historical latch is per rollout.
    margins=torch.stack(((gap-.018)/.004,(roll-.04)/.012,(right_down-.010)/.003,
        (s[:,108]/weight-.10)/.025,(s[:,117]/weight-.10)/.025,
        (.10-upward/weight)/.025,(.03-s[:,107]/weight)/.01),-1)
    opened=1-(1-previous_open)*(1-straight_gate(margins,1.).prod(-1))
    raw=action*adapter.scale[1]
    command=raw.clamp(adapter.limits[:,0],adapter.limits[:,1])
    state=dict(left_gap=gap,com_edge=c[:,1]-.320-pos[:,1],x_error=pos[:,0]-(c[:,0]-.1525),
        yaw=torch.atan2(rot[:,1,0],rot[:,0,0]),pos=pos,height=height,roll=roll,
        platform_load=s[:,117],weight=weight,hand_orientation_error=angles,reach=reach,
        bottom_load=s[:,107:109],natural_open_history=opened,right_down=right_down,
        left_up_force=upward,speed=s[:,101:104].norm(dim=-1),spin=s[:,104:107].norm(dim=-1),
        contact_speed=torch.stack(speeds,1),body_force=s[:,120],arm_table_force=s[:,119],
        hand_table_force=s[:,115:117],command_limit_excess=(raw-command).abs())
    zeros=torch.zeros_like(opened)
    reward,_=logic.reward(state,qd,zeros,zeros)
    return reward,opened,poses[:,:,:3,3]


def calibrate(args):
    import torch
    from ar5.tasks.side_move.joint.supermimic.adapter import Adapter
    from ar5.tasks.side_move.stage1_probe.env import arm
    from ar5.tasks.side_move.joint.runner import atomic_json,save
    dataset=torch.load(args.data,map_location='cpu',weights_only=False)
    data=dataset['data']
    p=dataset['adapter']
    adapter=Adapter(p['active_ids'].tolist(),p['limits'],p['scale'])
    arms=[arm(k,'cpu') for k in ('L','R')]
    valid=(data['stage']==1)&(data['valid']>0)
    split=dataset['manifest']['train_worlds']
    train=valid.clone()
    train[:,split:]=False
    test=valid.clone()
    test[:,:split]=False
    weight=data['c'][train][:,7]*9.81
    x=force_features(data['next_s'][train],weight).double()
    y=(data['left_up_force'][train]/weight).double()
    coefficients=torch.linalg.solve(x.T@x+.01*torch.eye(x.shape[1],dtype=x.dtype),x.T@y).float()
    frame={k:data[k][test] for k in ('c','ref','stage')}
    frame['s']=data['next_s'][test]
    act=data['action'][test]
    opened=data['aux'][test][:,4]
    predicted,latch,palms=reconstruct(frame,adapter,arms,coefficients,opened,act)
    actual_force=data['left_up_force'][test]
    oracle,_,_=reconstruct(frame,adapter,arms,coefficients,opened,act,actual_force)
    actual=.1*data['dense'][test]-adapter.command(act,frame['stage'])[1]
    palm_error=(palms-data['palms'][test]).norm(dim=-1)
    report=dict(train_rows=int(train.sum()),heldout_rows=int(test.sum()),
        dense_rmse=float((predicted-actual).square().mean().sqrt()),
        oracle_force_dense_rmse=float((oracle-actual).square().mean().sqrt()),
        palm_position_rmse_m=float(palm_error.square().mean().sqrt()),
        latch_accuracy=float((latch.bool()==data['open_event'][test]).float().mean()),
        train_open_rows=int((train & data['open_event']).sum()),
        train_successes=int((train & data['success']).sum()))
    if not torch.isfinite(predicted).all() or report['palm_position_rmse_m']>.002:
        raise ValueError(f'Native FK reconstruction failed: {report}')
    save(args.output,dict(coefficients=coefficients,report=report))
    atomic_json(args.output.with_suffix('.json'),report)


if __name__=='__main__':
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    app=AppLauncher(args)
    try:
        calibrate(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
