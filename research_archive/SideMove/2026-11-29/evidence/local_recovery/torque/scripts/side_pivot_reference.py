"""Physical, rule-only lateral push / gravity pivot / bilateral underside lift.

Only initial scene/robot states are written. The free 1kg box receives no
prescribed pose, velocity, weld, external force or hidden assistance afterwards.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

LABELS = ['初始准备','接近：左手推、右手在台外准备','左手建立接触','左推：右手随箱托底','重心过边：右手下让、重力倾转','左手小退','左手弯指下降','左手插入底边中部','双手建立承托','右手抬升、箱体调平离台','双手搬至胸前','稳定保持']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parameters',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--render',action='store_true')
    p.add_argument('--view-env',type=int,default=0)
    a=p.parse_args();sys.argv=sys.argv[:1];a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    configs=json.loads(a.parameters.read_text());configs=[configs] if isinstance(configs,dict) else configs;n=len(configs)
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,enable_cameras=a.render,fast_shutdown=True,device='cuda:0',multi_gpu=False,kit_args='--/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false'))
    env=video=None
    try:
        import torch
        import numpy as np
        from types import SimpleNamespace
        from ar5.reference.scene import build,arm,individual,JOINTS
        from isaaclab.utils.math import matrix_from_quat
        from ar5.reference.kinematics import smooth
        HOOK_HAND=[.05,.05,.65,.65,.65,.65]
        CLAMP_HAND=[.05,.05,.30,.30,.30,.30]
        HOOK_HEIGHT=.135
        HOOK_GAP=.020
        ARM_VELOCITY=[1.5]*7
        ARM_EFFORT=[108.,108.,66.,66.,19.,19.,19.]
        ARM_KP=[600.,600.,600.,600.,120.,120.,120.]
        torch.set_num_threads(4)
        env=u=build(configs)
        dt=1/50
        def arr(x):return torch.tensor(x,device=u.device,dtype=torch.float32)
        def val(k,d):return arr([c.get(k,d) for c in configs])
        def mixR(A,B,t):
            U,_,V=torch.linalg.svd((1-t[:,None,None])*A+t[:,None,None]*B)
            R=U@V;U[:,:,-1]*=torch.linalg.det(R)[:,None];return U@V
        h=val('h',.26);cx=val('x',.22);cy=val('y',.22);edge=cy-.320
        b0=torch.stack((cx,cy,h+.0625),-1);platform=torch.stack((cx-.1725+.325,cy,h-.10),-1)
        origins=u.scene.env_origins;box=u.scene['object_0'];scene=u._heavy_scene
        for k,shape in [('center',(n,3)),('height',(n,)),('platform',(n,3)),('edge',(n,3)),('goal',(n,3)),('distance',(n,))]:scene[k]=torch.zeros(*shape,device=u.device)
        scene['size']=arr([.345,.64,.125]).expand(n,3).clone()
        scene['center'][:]=b0;scene['height'][:]=h;scene['platform'][:]=platform;scene['edge'][:]=torch.stack((cx-.1725,cy,h),-1);scene['goal'][:]=torch.stack((val('goal_x',.28),torch.zeros_like(h),val('goal_z',.40)),-1)
        identity=arr([1.,0,0,0]).expand(n,4)
        for name,pos in [('table',platform),('object_0',b0)]:
            u.scene[name].write_root_pose_to_sim(torch.cat((pos+origins,identity),-1));u.scene[name].write_root_velocity_to_sim(torch.zeros(n,6,device=u.device))
        scene['distance'][:]=cx;u._o55_start_z[:]=b0[:,2]
        design=dict(ready={s:dict(arm=configs[0]['ready'][tag]) for s,tag in [('right','R'),('left','L')]},hand_open_active_rad=[.05]*6);robots={'right':u.scene['robot'],'left':u.scene['robot']};arms={};cmd={};terms={};p0={};R0={};hook={}
        for side,robot in robots.items():
            js=u._identified_indices[side][0];q=robot.data.joint_pos.clone();q[:,js]=arr(design['ready'][side]['arm']+design['hand_open_active_rad'])
            if side=='left':q[:,js[:7]]=arr([c.get('left_home',design['ready'][side]['arm']) for c in configs])
            for m in JOINTS['mimic_joints']:q[:,robot.joint_names.index(m['name'])]=q[:,robot.joint_names.index(m['parent'])]*m['mult']+m['offset']
            robot.write_joint_state_to_sim(q,torch.zeros_like(q));term=SimpleNamespace(hand=u.hand[side]);term.hand.reference=q[:,js[7:]].clone();terms[side]=term;cmd[side]=q[:,js[:7]].clone();arms[side]=arm('R' if side=='right' else 'L',u.device)
            T,_=arms[side].fk_jac(cmd[side]);p0[side]=T[:,:3,3];R0[side]=T[:,:3,:3]
            sg=-1 if side=='right' else 1
            r=arr([[-sg,0,0],[0,sg,0],[0,0,-1]]).expand(n,3,3).clone()
            hook[side]=r.clone()
        contact_dumped=set()
        attempts=[]
        def forbidden(*args,**kwargs):attempts.append('object state/force write');raise RuntimeError('Dynamic box cannot be prescribed')
        for name in ['write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque']:setattr(box,name,forbidden)
        phase=torch.zeros(n,dtype=torch.long,device=u.device);age=torch.zeros_like(h);failed=torch.zeros(n,dtype=torch.bool,device=u.device);success=failed.clone();hold=torch.zeros_like(phase);dwell=torch.zeros_like(phase)
        anchors={s:p0[s].clone() for s in robots};anchorR={s:R0[s].clone() for s in robots};captured=b0.clone();capR=torch.eye(3,device=u.device).expand(n,3,3).clone();pivot=b0.clone()
        graspLocal={s:torch.zeros(n,3,device=u.device) for s in robots};graspR={s:hook[s].clone() for s in robots}
        ztrim={s:torch.zeros_like(h) for s in robots};squeeze={s:torch.zeros_like(h) for s in robots};commands_last={s:p0[s].clone() for s in robots}
        velocity=arr(ARM_VELOCITY);effort=arr(ARM_EFFORT);kp=arr(ARM_KP);peakv=torch.zeros_like(h);peakt=torch.zeros_like(h);ikmax={s:torch.zeros_like(h) for s in robots};events=[];trace=[]
        duration={0:.6,1:2.5,2:.8,3:5.,4:1.2,5:.35,6:.8,7:1.,8:1.,9:3.,10:3.}
        if a.render:video=Video(u,a.output,a.view_env,LABELS)
        for step in range(a.steps):
            s=u.state();pos=box.data.root_pos_w-origins;R=matrix_from_quat(box.data.root_quat_w);v=box.data.root_lin_vel_w
            bottom_left=pos+(R@arr([0,.32,-.0625])[None,:,None]).squeeze(-1);bottom_right=pos+(R@arr([0,-.32,-.0625])[None,:,None]).squeeze(-1)
            roll=torch.atan2(R[:,2,1],R[:,2,2]);gap=bottom_left[:,2]-h
            real={side:robot.data.body_pos_w[:,u._identified_indices[side][1]]-origins for side,robot in robots.items()}
            complete=torch.zeros_like(failed)
            for ph in [0,1,2,5,6]:complete|=(phase==ph)&(age>=val('duration_'+str(ph),duration[ph]))
            complete|=(phase==3)&(pos[:,1]<=edge-val('over_edge',.010))&(age>2.)
            ready=(gap>val('insert_gap',.025))&(roll>.05)&(s['bottom_load'][:,0]>.10)&(v.norm(dim=-1)<.12)
            dwell=torch.where((phase==4)&ready,dwell+1,torch.where(phase==4,torch.zeros_like(dwell),dwell))
            complete|=(phase==4)&(age>1.)&(dwell>=5)
            complete|=(phase==7)&(age>1.)&(s['bottom_load'][:,1]>.25)
            complete|=(phase==8)&(age>=val('duration_8',.2))&(s['bottom_load']>.25).all(-1)
            complete|=(phase==9)&(age>duration[9])&(s['clearance']>.025)&(s['tilt']<.2)
            complete|=(phase==10)&(age>duration[10])
            watchdog=((phase==3)&(age>11))|((phase==4)&(age>6))|((phase==7)&(age>5))|((phase==8)&(age>5))|((phase==9)&(age>7))|((phase==11)&(age>7))
            watchdog&=~success
            newly=watchdog&~failed
            for ix in newly.nonzero().flatten().cpu().tolist():events.append(dict(t=step*dt,env=ix,phase=int(phase[ix]),reason='physical_gate_timeout'))
            if step==0:(a.output/'startup_pre_step_state.json').write_text(json.dumps({k:s[k].tolist() for k in ['body_force','arm_table_force','tilt','clearance']},indent=2))
            # Filtered contact storage is meaningful only after an integrated step.
            contact_bad=((s['body_force']>120)|(s['arm_table_force']>10)) if step>0 else torch.zeros_like(failed)
            failed|=watchdog|(pos[:,2]<.06)|(s['tilt']>1.0)|contact_bad
            ids=(complete&~failed&~success).nonzero().flatten()
            for ix in ids.cpu().tolist():
                old=int(phase[ix]);phase[ix]+=1;age[ix]=0;dwell[ix]=0
                events.append(dict(t=step*dt,env=ix,old=old,new=int(phase[ix]),center_y=float(pos[ix,1]),edge_y=float(edge[ix]),roll=float(roll[ix]),left_gap=float(gap[ix]),bottom=s['bottom_load'][ix].tolist()))
                for side in robots:
                    anchors[side][ix]=real[side][ix];anchorR[side][ix]=matrix_from_quat(robots[side].data.body_quat_w[:,u._identified_indices[side][1]])[ix];ztrim[side][ix]=0
                captured[ix]=pos[ix];capR[ix]=R[ix]
                if phase[ix]==9:
                    pivot[ix]=bottom_left[ix]
                    for side in robots:
                        graspLocal[side][ix]=R[ix].T@(real[side][ix]-pos[ix]);graspR[side][ix]=R[ix].T@anchorR[side][ix]
            for j,(side,robot) in enumerate(robots.items()):
                sign=-1 if side=='right' else 1;js=u._identified_indices[side][0];target=anchors[side].clone();desired=hook[side].clone();hand=arr(HOOK_HAND).expand(n,-1).clone();hand[:,2:]=val('curl',.65)[:,None]
                thumb_open=val('open_thumb',0).bool();hand[thumb_open,:2]=arr([.052,.0222])
                legacy=val('legacy_hook',0).bool();hand[legacy]=arr([.052,.0222,.8074,.809,.8112,.8066])
                f=torch.zeros(n,3,device=u.device)
                for ph in range(12):
                    mask=(phase==ph)&~failed&~success
                    if not mask.any():continue
                    t=smooth(age/val('duration_'+str(ph),duration.get(ph,1.)))
                    C=pos.clone();C[:,0]=cx;rr=R;local=torch.stack((val('support_x',-.025),sign*(.32+val('hook_gap',HOOK_GAP)),torch.full_like(h,-.0625+HOOK_HEIGHT)),-1)
                    if ph<=3 and side=='left':local[:,0]=val('push_x',-.03);local[:,1]=.32+val('push_gap',.006);local[:,2]=val('push_z',.12);hand[mask]=arr(CLAMP_HAND)
                    goal=C+(rr@local[...,None]).squeeze(-1);gr=rr@hook[side]
                    if ph==0:goal=p0[side];gr=R0[side];hand[mask]=arr(design['hand_open_active_rad'])
                    if ph==1:
                        if side=='right':goal=torch.stack((cx,edge-val('ready_gap',.075),h+HOOK_HEIGHT+val('ready_z',.012)),-1)
                        else:goal=b0+local
                        goal=(1-t[:,None])*anchors[side]+t[:,None]*goal;gr=mixR(anchorR[side],hook[side],t)
                        if side=='left':
                            # First get outside the left wall while behind the
                            # front edge, then advance X, then make contact.
                            t1=smooth(age/(.45*val('duration_1',2.5)))
                            t2=smooth((age-.45*val('duration_1',2.5))/(.40*val('duration_1',2.5)))
                            t3=smooth((age-.85*val('duration_1',2.5))/(.15*val('duration_1',2.5)))
                            outer=cy+.32+val('approach_gap',.028)
                            goal[:,0]=(1-t2)*anchors[side][:,0]+t2*(cx+val('push_x',-.03))
                            goal[:,1]=(1-t1)*anchors[side][:,1]+t1*outer-t3*(val('approach_gap',.028)-val('push_gap',.006))
                            goal[:,2]=(1-t1)*anchors[side][:,2]+t1*(b0[:,2]+val('push_z',.12))
                            gr=mixR(anchorR[side],hook[side],t1)
                    if ph==2:
                        if side=='right':goal=anchors[side]
                        else:
                            goal=b0+local
                            f[mask,1]=-val('contact_force',3.)[mask]
                    if ph==3:
                        rr=torch.eye(3,device=u.device).expand(n,3,3)
                        goal=C+local;gr=hook[side]
                        if side=='left':
                            goalcy=cy-(.32+val('over_edge',.010)+val('push_margin',.025))*t
                            # The pusher follows a bounded translating motor
                            # target, instead of chasing the box at fixed gap.
                            goal[:,1]=torch.maximum(goalcy+.32+val('push_gap',.006),pos[:,1]+.32+val('push_gap',.006)-val('push_compliance',.04))
                            force=(val('push_bias',3.3)+val('push_gain',45.)*(pos[:,1]-goalcy)+val('push_damping',7.)*v[:,1]).clamp_min(0)
                            force=torch.minimum(force,val('push_max',10.))
                            f[mask,1]=-force[mask]
                        else:
                            exposed=(cy-pos[:,1]).clamp_min(0);blend=smooth((exposed-.015)/.035);initial=torch.stack((cx,edge-val('ready_gap',.075),h+HOOK_HEIGHT+val('ready_z',.012)),-1)
                            goal=(1-blend[:,None])*initial+blend[:,None]*goal
                            ztrim[side]=torch.where(mask&(exposed>.05),(ztrim[side]+.003*dt*(val('receive_load',.7)-s['bottom_load'][:,j])).clamp(-.006,.025),ztrim[side])
                            goal[:,2]=torch.maximum(goal[:,2],h+HOOK_HEIGHT-.001)+ztrim[side]
                    if ph==4:
                        if side=='left':
                            local[:,0]=val('push_x',-.03);local[:,1]=.32+.035;local[:,2]=val('push_z',.12);hand[mask]=arr(CLAMP_HAND);goal=C+(R@local[...,None]).squeeze(-1)
                        else:
                            floor=h+HOOK_HEIGHT-val('drop',.045)*smooth(age/.8)
                            catch_gain=val('catch_gain',.006)
                            ztrim[side]=torch.where(mask&(gap>.018),(ztrim[side]+catch_gain*dt*(val('catch_load',.6)-s['bottom_load'][:,0])).clamp(-.006,.015),ztrim[side])
                            goal[:,2]=floor+ztrim[side]
                    if ph in [4,5,6,7,8]:
                        ny=val('no_yaw_follow',0).bool();rt=torch.zeros_like(R);rt[:,0,0]=1;rt[:,1,1]=torch.cos(roll);rt[:,1,2]=-torch.sin(roll);rt[:,2,1]=torch.sin(roll);rt[:,2,2]=torch.cos(roll);rr=torch.where(ny[:,None,None],rt,rr);gr=rr@hook[side]
                        gy=C+(rr@local[...,None]).squeeze(-1)
                        if ph==4 and side=='right':gy[:,2]=goal[:,2]
                        goal=torch.where(ny[:,None],gy,goal)
                    if ph in [5,6,7,8]:
                        if side=='left':
                            local[:,0]=torch.where(phase==5,val('push_x',-.03),torch.zeros_like(h))
                            local[:,1]=.32+(val('insert_retreat',.055) if ph in [5,6] else val('hook_gap',HOOK_GAP))
                            if ph==5:local[:,2]=val('push_z',.12)
                            goal=C+(rr@local[...,None]).squeeze(-1)
                            if ph in [5,6,7]:goal=(1-t[:,None])*anchors[side]+t[:,None]*goal;gr=mixR(anchorR[side],rr@hook[side],t)
                        else:goal[:,2]=torch.maximum(goal[:,2],h+HOOK_HEIGHT-val('drop',.045))
                        if ph in [7,8]:
                            probe=mask&val('load_probe',0).bool();ztrim[side]=torch.where(probe,(ztrim[side]+val('probe_gain',.008)*dt*(val('probe_load',.8)-s['bottom_load'][:,j])).clamp(-.005,.025),ztrim[side]);goal[:,2]+=torch.where(probe,ztrim[side],0.)
                        if ph==8:
                            f[mask,2]=val('preload',0.)[mask]
                            fr=val('freeze8',0).bool();goal=torch.where(fr[:,None],anchors[side],goal);gr=torch.where(fr[:,None,None],anchorR[side],gr)
                    if ph==9:
                        rr=mixR(capR,torch.eye(3,device=u.device).expand(n,3,3),t)
                        C=pivot-(rr@arr([0,.32,-.0625])[None,:,None]).squeeze(-1)
                        C[:,2]+=val('level_raise',.035)*t
                        goal=C+(rr@local[...,None]).squeeze(-1);gr=rr@hook[side]
                    if ph in [10,11]:
                        destination=torch.stack((val('goal_x',.28),torch.zeros_like(h),val('goal_z',.40)),-1)
                        C=(1-t[:,None])*captured+t[:,None]*destination if ph==10 else destination
                        rr=torch.eye(3,device=u.device).expand(n,3,3);goal=C+local;gr=hook[side]
                    if ph>=9:
                        cg=val('capture_grasp',0).bool();goal=torch.where(cg[:,None],C+(rr@graspLocal[side][...,None]).squeeze(-1),goal);gr=torch.where(cg[:,None,None],rr@graspR[side],gr)
                    if ph>=8:
                        # Motor-side Cartesian load compensation only. The box
                        # still receives forces solely through real contacts.
                        f[mask,1]=-sign*val('squeeze',4.)[mask]
                        if ph>=9:f[mask,1]=-sign*val('carry_squeeze',configs[0].get('squeeze',4.))[mask]
                        if ph>=9:f[mask,2]=val('lift_force',3.)[mask]
                    if ph>=9:
                        bias=val('carry_pitch_bias',0.)*smooth(age/.8) if ph==9 else val('carry_pitch_bias',0.)
                        rb=torch.zeros_like(R);rb[:,0,0]=torch.cos(bias);rb[:,0,2]=torch.sin(bias);rb[:,1,1]=1;rb[:,2,0]=-torch.sin(bias);rb[:,2,2]=torch.cos(bias);gr=rb@gr
                        hand[mask&val('close_thumb_carry',0).bool(),:2]=arr(HOOK_HAND[:2])
                    target[mask]=goal[mask];desired[mask]=gr[mask]
                # Correct small yaw/fore-aft drift through real hand contacts.
                heading=torch.atan2(R[:,1,0],R[:,0,0])
                stab=((phase>=3)&(phase<=8))&~failed
                fx=(25*(cx-pos[:,0])-5*v[:,0]).clamp(-2.,2.)
                f[:,0]+=torch.where(stab,fx,0.)
                if side=='left':
                    adjust=(val('yaw_gain',.10)*heading+val('yaw_damping',.025)*box.data.root_ang_vel_w[:,2]).clamp(-.025,.045)
                    target[:,0]+=torch.where(phase==3,adjust,0.)
                qgoal,ikerr=arms[side].solve(cmd[side],target,desired,iterations=10,rotation_weight=val('right_rotation_weight',.12) if side=='right' else val('rotation_weight',.035))
                ikmax[side]=torch.maximum(ikmax[side],ikerr)
                _,jac=arms[side].fk_jac(cmd[side]);offset=(jac[:,:3].transpose(1,2)@f[...,None]).squeeze(-1)/kp
                qgoal=(qgoal+offset).clamp(arms[side].lower,arms[side].upper);qgoal[failed|success]=cmd[side][failed|success]
                delta=(qgoal-cmd[side]);scale=(velocity*dt/delta.abs().clamp_min(1e-9)).amin(-1).clamp_max(1.);cmd[side]+=delta*scale[:,None]
                robot.set_joint_position_target(cmd[side],joint_ids=js[:7]);terms[side].hand.command(hand.clamp(terms[side].hand.lower,terms[side].hand.upper));commands_last[side]=target
            for _ in range(6):
                u.compensate()
                u.scene.write_data_to_sim();u.sim.step(render=False);u.scene.update(u.physics_dt);u._sim_step_counter+=1
                for side,robot in robots.items():
                    js=u._identified_indices[side][0][:7];peakv=torch.maximum(peakv,(robot.data.joint_vel[:,js].abs()/velocity).amax(-1));peakt=torch.maximum(peakt,(robot.data.applied_torque[:,js].abs()/effort).amax(-1))
            u.common_step_counter+=1;u.episode_length_buf+=1;s=u.state();pos=box.data.root_pos_w-origins;R=matrix_from_quat(box.data.root_quat_w)
            palm=s['palm_load']
            leftpt=pos+(R@arr([0,.32,-.0625])[None,:,None]).squeeze(-1);rightpt=pos+(R@arr([0,-.32,-.0625])[None,:,None]).squeeze(-1)
            good=(phase==11)&(s['clearance']>.03)&(s['tilt']<.22)&(s['bottom_load']>.8).all(-1)&(s['bottom_load'].sum(-1)>.65*s['weight'])&(s['platform_load']<.2)&(s['speed']<.08)&(s['spin']<.5)&(s['support_x'].abs()<.05).all(-1)
            hold=torch.where(good,hold+1,0);success|=hold>=150
            if u._invalid_physics().any():raise RuntimeError('Nonfinite native physics')
            row={k:v.cpu().tolist() for k,v in s.items() if isinstance(v,torch.Tensor)}
            row.update(t=(step+1)*dt,phase=phase.tolist(),holding=hold.tolist(),failed=failed.tolist(),box=pos.tolist(),quaternion=box.data.root_quat_w.tolist(),velocity=box.data.root_lin_vel_w.tolist(),angular_velocity=box.data.root_ang_vel_w.tolist(),left_gap=(leftpt[:,2]-h).tolist(),right_gap=(rightpt[:,2]-h).tolist(),com_edge=(pos[:,1]-edge).tolist(),roll=torch.atan2(R[:,2,1],R[:,2,2]).tolist(),palm_load=palm.tolist(),palms={side:(robot.data.body_pos_w[:,u._identified_indices[side][1]]-origins).tolist() for side,robot in robots.items()},joints={side:robot.data.joint_pos.tolist() for side,robot in robots.items()},joint_velocities={side:robot.data.joint_vel.tolist() for side,robot in robots.items()},arm_commands={side:cmd[side].tolist() for side in robots},hand_commands={side:terms[side].hand.reference.tolist() for side in robots},requested_palms={side:commands_last[side].tolist() for side in robots},yaw=torch.atan2(R[:,1,0],R[:,0,0]).tolist(),joint_names={side:robot.joint_names for side,robot in robots.items()} if not trace else None)
            trace.append(row)
            if video and step%3==0:video.add(row)
            if step%100==0:(a.output/'progress.json').write_text(json.dumps(dict(step=step,phase=phase.tolist(),failed=failed.tolist(),box=pos.tolist(),bottom=s['bottom_load'].tolist(),tilt=s['tilt'].tolist(),clearance=s['clearance'].tolist(),palm=palm.tolist(),holding=hold.tolist())))
            age+=dt
            if (success|failed).all() or (a.render and (success[a.view_env] or failed[a.view_env])):break
        report=dict(no_training=True,policies_loaded=0,box_mass_kg=1.,box_size_xyz_m=[.345,.640,.125],platform_size_xyz_m=[.65,.640,.20],robot_base_fixed=True,new_robot_DOF=0,policy_hz=50,physics_hz=300,parameters=configs,robot='AR5 + ZWHAND-B06',asset_sha256=__import__('hashlib').sha256((__import__('ar5').ROOT/'assets/AR5/usd/configuration/ar5_b06_full_base.usd').read_bytes()).hexdigest(),self_collision_native=False,initial_box=b0.tolist(),platform_center=platform.tolist(),right_platform_edge_y=edge.tolist(),object_write_attempts=attempts,phase_resets=0,events=events,success=success.tolist(),failed=failed.tolist(),final_phase=phase.tolist(),max_arm_speed_ratio=peakv.tolist(),max_arm_effort_ratio=peakt.tolist(),max_commanded_IK_position_error_m={s:x.tolist() for s,x in ikmax.items()},final={k:trace[-1][k] for k in ['box','clearance','tilt','bottom_load','palm_load','support_x','finger_count','platform_load','left_gap','right_gap','com_edge','holding']})
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');(a.output/'trace.json').write_text(json.dumps(trace)+'\n');(a.output/'executed_script.py').write_text(Path(__file__).read_text());print(json.dumps(report,indent=2),flush=True)
        if video:video.close();video=None
    except BaseException as error:
        (a.output/'error.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()),indent=2))
        raise
    finally:
        if video:video.close()
        if env:env.close()
        # Standalone reference worker: avoid Kit teardown spinning with retained sensor views.
        sys.stdout.flush();sys.stderr.flush();__import__('os')._exit(1 if (a.output/'error.json').exists() else 0)


class Video:
    def __init__(self,u,out,view,labels):
        import numpy as np
        import imageio.v2 as iio
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom,Gf
        from PIL import ImageFont
        self.u,self.out,self.view,self.labels,self.np=u,out,view,labels,np;self.anns=[];self.keys={};self.frames=[]
        stage=omni.usd.get_context().get_stage();origin=u.scene.env_origins[view].cpu().numpy()
        for i in range(u.num_envs):
            if i!=view:UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
        for i,(eye,target) in enumerate([((1.50,-1.60,1.40),(.30,.03,.65)),((1.25,.95,.90),(.30,.03,.62))]):
            path=f'/World/SidePivot/Camera{i}';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(22.);cam.CreateClippingRangeAttr(Gf.Vec2f(.005,20.));u.sim.set_camera_view(np.array(eye)+origin,np.array(target)+origin,path)
            product=rep.create.render_product(path,(768,432));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([product]);self.anns.append(ann)
        self.font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23);self.writer=iio.get_writer(str(out/'side_pivot_reference.mp4'),fps=50/3,codec='libx264',quality=7,macro_block_size=16,ffmpeg_params=['-threads','1','-movflags','+faststart'])
        for _ in range(8):u.sim.render()
    def add(self,row):
        from PIL import Image,ImageDraw
        i=self.view;p=row['phase'][i];before=self.u.scene['object_0'].root_physx_view.get_transforms().clone()
        for _ in range(2):self.u.sim.render()
        assert before.equal(self.u.scene['object_0'].root_physx_view.get_transforms())
        im=Image.new('RGB',(1536,704),'#101820');d=ImageDraw.Draw(im)
        d.text((15,5),f'AR5/B06 侧推—重力倾转—双手托底：规则参考（无训练） | t={row["t"]:.2f}s | {self.labels[p]}',font=self.font,fill='white')
        for j,ann in enumerate(self.anns):im.paste(Image.fromarray(self.np.asarray(ann.get_data())[...,:3]),(j*768,48))
        lines=[f'重心到平台右边缘 Y：{row["com_edge"][i]*1000:+.1f} mm（负值=越过）；左侧缝隙 {row["left_gap"][i]*1000:.1f} mm；倾角 {row["tilt"][i]*180/self.np.pi:.1f}°',f'四指底部承力 右/左 {row["bottom_load"][i][0]:.2f}/{row["bottom_load"][i][1]:.2f} N；平台承力 {row["platform_load"][i]:.2f} N',f'掌面侧壁力 右/左 {row["palm_load"][i][0]:.2f}/{row["palm_load"][i][1]:.2f} N；承力中心 X {row["support_x"][i][0]*1000:.1f}/{row["support_x"][i][1]*1000:.1f} mm（空载无效）',f'整箱离台 {row["clearance"][i]*1000:.1f} mm；holding {row["holding"][i]/50:.2f}s；双臂底座固定，平台宽度=箱长=64cm',('原生物理仿真记录回放：箱体由重力与真实接触运动，无搬动物体、外力或焊接辅助。' if row.get('recording_replay') else '箱体完全由重力与真实碰撞响应运动；仅向机械臂/手部下发受限关节目标。')]
        for j,line in enumerate(lines):d.text((15,490+39*j),line,font=self.font,fill='#d8e6ef')
        self.writer.append_data(self.np.asarray(im));self.keys[p]=im.copy()
        if p in [4,5,6,7] and len(self.frames)<180:self.frames.append((im.copy(),row['t'],p))
    def close(self):
        for p,im in self.keys.items():im.save(self.out/f'phase_{p:02d}.png')
        if self.frames:
            from PIL import ImageDraw
            for im,tm,ph in self.frames:
                d=ImageDraw.Draw(im);d.rectangle((0,0,1536,44),fill='#101820');d.text((15,5),f'关键片段·4倍慢放 | 原始时间 t={tm:.2f}s | {self.labels[ph]}',font=self.font,fill='#ffd27d')
                for _ in range(4):self.writer.append_data(self.np.asarray(im))
        self.writer.close()


if __name__=='__main__':main()
