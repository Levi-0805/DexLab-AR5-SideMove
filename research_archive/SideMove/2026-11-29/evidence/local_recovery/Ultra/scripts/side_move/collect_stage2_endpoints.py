"""Collect actual successful Stage2 policy terminal states for Stage3 resets."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=128)
    p.add_argument('--seed',type=int,default=20371110)
    p.add_argument('--output',type=Path,required=True)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    app=AppLauncher(args);status=0
    try: run(args)
    except BaseException:
        import traceback
        traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


def run(args):
    import hashlib
    import torch
    from ar5.tasks.side_move.stage2_probe.env import Stage2Env
    from ar5.tasks.side_move.stage2_probe.logic import initial_gate
    from ar5.tasks.side_move.stage1_probe.ppo import ActorCritic
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    env=Stage2Env(args.num_envs,args.device,args.seed)
    payload=torch.load(args.checkpoint,map_location=env.device,weights_only=False)
    assert payload['manifest']['recipe']=='s2-v2'
    model=ActorCritic(env.observation_dim,env.ready/env.scale,env.initial_std,False).to(env.device)
    model.load_state_dict(payload['model']);model.eval()
    env.physics(450);env.set_reference();s=env.state();valid=initial_gate(s)
    alive=valid.clone();success=torch.zeros_like(valid);failed=torch.zeros_like(valid)
    accepted=[];fixtures=[];obs=env.observation(s)
    with torch.no_grad():
        for step in range(env.max_steps):
            obs,_,done,info=env.step(model.actor(obs),auto_reset=False)
            ids=(alive&info['success']).nonzero().flatten()
            if len(ids):
                batch=env.capture(ids);accepted.append(batch)
                for j in range(min(len(ids),8-len(fixtures))):
                    i=int(ids[j]);fixtures.append(dict(name=f'stage2-policy-u{payload["iteration"]}-lane{i}',
                        joint_names=env.robot.joint_names,**{k:v[j].tolist() for k,v in batch.items()}))
            success|=alive&info['success'];failed|=alive&info['failed'];alive&=~done
            if not alive.any():break
    if not accepted:raise RuntimeError('No genuine Stage2 policy endpoints collected')
    states={k:torch.cat([b[k] for b in accepted]) for k in accepted[0]}
    receipt=dict(task='SideMove/Stage2Probe',kind='fresh DR first-episode policy evaluation and terminal-state collection',
        seed=args.seed,candidates=env.num_envs,qualified_initial_states=int(valid.sum()),rejected_initial_states=int((~valid).sum()),
        successes=int(success.sum()),failures=int(failed.sum()),source_iteration=payload['iteration'],
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),terminal_states=len(states['q']))
    torch.save(dict(stage=3,validated=True,states=states,origin='successful Stage2 policy terminal states',receipt=receipt),args.output/'endpoints.pt')
    (args.output/'collection.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (args.output/'fixtures.json').write_text(json.dumps(dict(origin=receipt,fixtures=fixtures),indent=2)+'\n')
    # Measure the palm collision geometry in the body frame for grasp design.
    from pxr import UsdGeom
    import omni.usd
    stage=omni.usd.get_context().get_stage();cache=UsdGeom.XformCache()
    for side in ('L','R'):
        root=stage.GetPrimAtPath(f'/World/envs/env_0/Robot/{side}_B06_base_link')
        bbox=UsdGeom.BBoxCache(0,['default']).ComputeUntransformedBound(root).ComputeAlignedRange()
        print('PALM_BODY_BOUNDS',side,list(bbox.GetMin()),list(bbox.GetMax()),flush=True)
    print('COLLECTION',json.dumps(receipt),flush=True)


if __name__=='__main__':main()
