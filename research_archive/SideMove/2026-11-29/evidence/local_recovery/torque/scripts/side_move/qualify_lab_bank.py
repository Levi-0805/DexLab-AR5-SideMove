"""Qualify retargeted reset proposals in native dynamics without object assistance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidates',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=128)
p.add_argument('--count',type=int,default=512)
p.add_argument('--holdout',type=int,default=128)
p.add_argument('--settle-controls',type=int,default=10)
p.add_argument('--pilot',action='store_true')
p.add_argument('--preload',action='store_true',help='Generate static PD initial references once; never add payload feedforward during stepping')
p.add_argument('--stage',type=int,choices=(1,2,3,4),help='Pilot diagnostics for one stage')
p.add_argument('--scan',action='store_true',help='Pilot grid of offline support/squeeze references')
p.add_argument('--support-factor',type=float,default=.5)
p.add_argument('--squeeze',type=float,default=2.)
p.add_argument('--hand-preload-scale',type=float,default=1.,help='Offline target error multiplier (old hand Kp/new hand Kp is .25)')
p.add_argument('--warmup-controls',type=int,default=0,help='Offline joint-pose integral settling for Stage4, followed by a frozen-target qualification')
p.add_argument('--pilot-bandwidth',type=float,help='Pilot-only fitted PD bandwidth override in Hz')
p.add_argument('--pilot-profile',choices=('candidate','warehouse'),help='Pilot-only source PD profile override')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
import torch
from ar5.robot_profile import lab_ready
from ar5.tasks.side_move.joint.env import JointEnv
from ar5.tasks.side_move.joint.state import unpack,capture
from ar5.tasks.side_move.joint.bootstrap import guards,unguard


def qualified(s,stage):
    safe=(s['body_force']<2.)&(s['arm_table_force']<2.)&(s['hand_table_force']<3.).all(-1)
    safe &= (s['speed']<.15)&(s['spin']<1.)&(s['tilt']<.4)
    weight=s['weight'];bottom=s['bottom_load']/weight[:,None]
    if stage==0:
        return safe&(s['platform_load']>.5*weight)&(s['com_edge']<-.10)
    if stage==1:
        return safe&(bottom[:,1]>.05)&(s['platform_load']>.05*weight)&(s['com_edge']>-.01)
    if stage==2:
        return safe&(bottom>.02).all(-1)&(s['platform_load']>.05*weight)&(s['left_gap']>-.005)
    return safe&(s['clearance']>.035)&(s['platform_load']<.05*weight)&(bottom>.07).all(-1)&(bottom.sum(-1)>.60)&(s['side_support_load']>.015*weight[:,None]).all(-1)


try:
    torch.set_num_threads(4);torch.manual_seed(20261125)
    payload=torch.load(a.candidates,map_location='cpu',weights_only=False)
    if (a.scan or a.stage or a.pilot_bandwidth or a.pilot_profile) and not a.pilot:raise ValueError('Stage/scan/gain selections require --pilot')
    env=JointEnv(a.num_envs,a.device,20261125,holding_ready=lab_ready(3));b=env.base
    if a.pilot_profile or a.pilot_bandwidth:
        from ar5.lab_model import ASSET
        gains=json.loads((ASSET/'reports/lab_arm_pd.json').read_text())['profiles'][a.pilot_profile or 'candidate']
        b.servo.kp=torch.tensor(gains['kp_nm_rad'],device=a.device)
        b.servo.kd=torch.tensor(gains['kd_nm_s_rad'],device=a.device)
    ids=torch.arange(a.num_envs,device=a.device)
    reorder=[payload['joint_names'].index(n) for n in b.robot.joint_names]
    records=[];banks={};indices={};started=time.time()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    for split,required in [('seeds',a.count),('holdout',a.holdout)]:
        banks[split]=[];indices[split]=[]
        for stage in range(4):
            if a.stage and stage!=a.stage-1:continue
            chunks=[];chosen=[];attempted=0
            pool=payload['candidates'][split][stage]
            for start in range(0,len(pool),a.num_envs):
                take=torch.arange(start,min(start+a.num_envs,len(pool)))
                n=len(take);selected=ids[:n];states=unpack(pool[take])
                states['q']=states['q'][:,reorder];states['qd']=states['qd'][:,reorder]
                b.restore(states,selected);b.scene.write_data_to_sim();b.sim.forward();b.scene.update(b.physics_dt)
                if a.pilot_bandwidth:
                    b.servo.kp_factor[selected]*=(a.pilot_bandwidth/3.)**2
                    b.servo.kd_factor[selected]*=a.pilot_bandwidth/3.
                if stage==3 and a.hand_preload_scale!=1.:
                    hand_actions=[*range(7,13),*range(20,26)]
                    hand_joints=[b.ids[k] for k in hand_actions]
                    measured=b.robot.data.joint_pos[selected][:,hand_joints]
                    columns=torch.tensor(hand_actions,device=a.device)
                    target=b.targets[selected[:,None],columns]
                    b.targets[selected[:,None],columns]=measured+a.hand_preload_scale*(target-measured)
                if a.preload:
                    # Offline reset proposal: a static PD reference, not an
                    # additional runtime compensator. Native stepping below
                    # still uses exactly the deployment controller.
                    servo=b.servo
                    q=b.robot.data.joint_pos[:,servo.ids]
                    preload=b.robot.root_physx_view.get_gravity_compensation_forces()[:,servo.ids]-servo.gravity()
                    if stage>=2:
                        for side,kin in enumerate(b.arms):
                            sl=slice(side*7,side*7+7)
                            T,J=kin.fk_jac(q[:,sl])
                            contact=b.box.data.root_pos_w-b.scene.env_origins
                            contact=contact.clone()
                            contact[:,1]+=.32 if side==0 else -.32
                            contact[:,2]-=.0625
                            force=torch.zeros(a.num_envs,3,device=a.device)
                            support=a.support_factor if stage==3 else .15
                            squeeze=a.squeeze if stage==3 else .5
                            if a.scan and stage==3:
                                support=torch.tensor([.5,.75,1.,1.5],device=a.device)[ids%4]
                                squeeze=torch.tensor([2.,5.,10.,15.],device=a.device)[ids//4%4]
                            force[:,2]=b.mass*9.81*support
                            force[:,1]=(-1 if side==0 else 1)*squeeze
                            moment=torch.linalg.cross(contact-T[:,:3,3],force)
                            wrench=torch.cat((force,moment),-1)
                            preload[:,sl]+=(J.transpose(1,2)@wrench[:,:,None]).squeeze(-1)
                    reference=q+preload/(servo.kp*servo.kp_factor)
                    from ar5.lab_control import LAG_LIMIT
                    reference=reference.clamp(q-LAG_LIMIT,q+LAG_LIMIT).clamp(servo.low,servo.high)
                    b.targets[selected[:,None],torch.tensor(servo.action_ids,device=a.device)]=reference[selected]
                    servo.reference[selected]=reference[selected]
                    servo.tau[selected]=(servo.kp*servo.kp_factor*(reference-q))[selected].clamp(-servo.cap,servo.cap)
                env.enter(selected,torch.full_like(selected,stage))
                original,attempts=guards(env)
                if stage==3 and a.warmup_controls:
                    pose=b.robot.data.joint_pos[:,b.ids].clone()
                    for _ in range(a.warmup_controls):
                        b.physics()
                        b.targets += .4*(pose-b.robot.data.joint_pos[:,b.ids])
                        b.targets.clamp_(b.limits[:,0],b.limits[:,1])
                ok=torch.ones(n,dtype=torch.bool,device=a.device)
                for tick in range(a.settle_controls):
                    b.physics()
                    if tick>=a.settle_controls-3:
                        s=env.state();ok &= qualified(s,stage)[:n]
                unguard(env,original)
                assert not attempts
                ok &= torch.isfinite(b.robot.data.joint_pos[:n]).all(-1)
                valid=selected[ok]
                if len(valid):
                    chunks.append(capture(b,valid));chosen.append(payload['indices'][split][stage][take[ok.cpu()]])
                attempted+=n
                row=dict(split=split,stage=stage+1,attempted=attempted,accepted=sum(len(x) for x in chunks),
                    elapsed=time.time()-started,median={k:s[k][:n].detach().median().item() for k in
                    ('speed','spin','clearance','com_edge','platform_load','body_force','arm_table_force','left_gap')},
                    bottom_load_median=s['bottom_load'][:n].median(0).values.cpu().tolist(),
                    side_support_median=s['side_support_load'][:n].median(0).values.cpu().tolist(),
                    max_target_error_rad=float((b.targets[:n,b.servo.action_ids]-b.robot.data.joint_pos[:n,b.servo.ids]).abs().max()))
                records.append(row);print('QUALIFY',json.dumps(row),flush=True)
                if stage==3:
                    print('GATES',json.dumps({
                        'airborne':int(((s['clearance']>.035)&(s['platform_load']<.05*s['weight']))[:n].sum()),
                        'bilateral_side':int((s['side_support_load']>.015*s['weight'][:,None]).all(-1)[:n].sum()),
                        'bilateral_bottom':int(((s['bottom_load']>.07*s['weight'][:,None]).all(-1)&(s['bottom_load'].sum(-1)>.6*s['weight']))[:n].sum()),
                        'safe_collision':int(((s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force']<3).all(-1))[:n].sum())}),flush=True)
                if a.scan:
                    for k in range(16):
                        mask=ids[:n]%16==k
                        print('SCAN',k,json.dumps(dict(accepted=int(ok[mask].sum()),
                            medians={key:s[key][:n][mask].median().item() for key in ('speed','spin','clearance','platform_load','tilt')},
                            bottom=s['bottom_load'][:n][mask].median(0).values.tolist(),
                            side=s['side_support_load'][:n][mask].median(0).values.tolist())),flush=True)
                a.output.with_suffix('.qualification.json').write_text(json.dumps(records,indent=2)+'\n')
                if a.pilot or sum(len(x) for x in chunks)>=required:break
            banks[split].append(torch.cat(chunks)[:required] if chunks else torch.empty(0,172))
            indices[split].append(torch.cat(chosen)[:required] if chosen else torch.empty(0,dtype=torch.long))
        if a.pilot:break
    if not a.pilot:
        if any(len(v)<count for split,count in [('seeds',a.count),('holdout',a.holdout)] for v in banks[split]):
            raise RuntimeError('Not enough physically qualified resets; see qualification report')
        seeds=torch.stack(banks['seeds']);heldout=torch.stack(banks['holdout'])
        readies=[]
        for stage_states in seeds:
            targets=unpack(stage_states)['target'];center=targets.median(0).values
            medoid=(targets-center).square().sum(-1).argmin()
            readies.append(targets[medoid].tolist())
        result=dict(recipe='sidemove-lab-torque-v1',robot_profile='dexgym-lab',validated=True,
            seeds=seeds,holdout=heldout,groups=torch.zeros(seeds.shape[:2],dtype=torch.long),
            holdout_groups=torch.zeros(heldout.shape[:2],dtype=torch.long),
            joint_names=b.robot.joint_names,holding_ready=readies[3],stage_ready=readies,
            provenance=dict(kind='Generated IK-retargeted resets, qualified with new-model dynamics; no old success labels',
                controller='explicit PD + bare-arm gravity, zero compensated friction residual',
                initial_reference='offline static load preload' if a.preload else 'retargeted pose',
                support_factor=a.support_factor,squeeze_n=a.squeeze,hand_preload_scale=a.hand_preload_scale,
                offline_pose_integral_controls=a.warmup_controls,
                object_writes_after_restore=0,source_sha256=payload['source_sha256'],
                candidate_sha256=hashlib.sha256(a.candidates.read_bytes()).hexdigest(),source_indices=indices),
            source_manifest=json.loads((ROOT/'assets/dexgym_lab/source_manifest.json').read_text()))
        physical_files=['ar5/lab_model.py','ar5/lab_control.py',
            'ar5/tasks/side_move/stage1_probe/scene.py','ar5/tasks/side_move/stage1_probe/env.py']
        result['physics_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in physical_files}
        result['provenance']['qualification_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result['provenance']['qualification_seconds']=a.settle_controls*.02
        result['provenance']['proposal_geometry']={key:payload.get(key) for key in
            ('holding_height_offset_m','holding_squeeze_offset_m','holding_left_squeeze_m')}
        torch.save(result,a.output)
        receipt=dict(recipe=result['recipe'],robot_profile='dexgym-lab',validated=True,
            states_per_stage=a.count,holdouts_per_stage=a.holdout,bank_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),
            model_commit=result['source_manifest']['commit'],qualification_seconds=a.settle_controls*.02)
        a.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('BANK_QUALIFIED',json.dumps(receipt),flush=True)
except BaseException:
    import traceback
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
