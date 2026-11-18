"""Reconstruct the native Open/Insert dense objective from predicted physics."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from ar5.tasks.side_move.joint.supermimic.rewards import force_features, reconstruct_open as reconstruct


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
