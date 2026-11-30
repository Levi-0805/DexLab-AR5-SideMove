"""Independent IK feasibility test. These actions never enter PPO training."""
import json
import torch
from ar5.reference.kinematics import smooth
from . import logic


def summarize(s):
    keys = ('pos','left_gap','com_edge','roll','tilt','speed','spin','bottom_load','finger_count',
            'platform_load','body_force','arm_table_force','hand_table_force','right_down',
            'insertion_depth','reach','left_up_force')
    return {k:s[k].detach().cpu().tolist() for k in keys}


@torch.no_grad()
def validate(env, output):
    env.reset(env.seed)
    env.physics(450)
    env.set_reference()
    initial = env.state(); valid = logic.initial_gate(initial)
    output.mkdir(parents=True, exist_ok=True)
    (output/'initial.json').write_text(json.dumps(dict(valid=valid.tolist(), state=summarize(initial)), indent=2)+'\n')
    print('INITIAL',json.dumps(dict(valid=int(valid.sum()),total=env.num_envs,
          gap=initial['left_gap'].tolist(), bottom=initial['bottom_load'].tolist(),
          table=initial['platform_load'].tolist(), palms=initial['palms'].tolist())),flush=True)
    trace = []; ever_open = torch.zeros_like(valid); passed = torch.zeros_like(valid)
    dwell_max = torch.zeros_like(env.age); no_box_writes = []
    def forbidden(*args, **kwargs):
        no_box_writes.append(True)
        raise RuntimeError('Validation cannot prescribe box state or forces after reset')
    for name in ('write_root_pose_to_sim','write_root_state_to_sim','write_root_velocity_to_sim','set_external_force_and_torque'):
        setattr(env.box, name, forbidden)
    anchors = initial['palms'].clone(); startR = initial['palm_R'].clone()
    command = env.targets.clone(); trim = torch.zeros(env.num_envs, device=env.device)
    left_trim = torch.zeros_like(trim)
    hook = torch.diag_embed(command.new_tensor([[-1.,1.,-1.],[1.,-1.,-1.]]))
    phase = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    age = torch.zeros(env.num_envs, device=env.device)
    events = []
    for step in range(350):
        s = env.state()
        transition = ((phase == 0)&(age >= 1.3)&env.opened) | ((phase == 1)&(age >= .4)) | ((phase == 2)&(age >= .8)) | ((phase == 3)&(age >= 1.))
        for i in transition.nonzero().flatten().tolist():
            phase[i] += 1; age[i] = 0
            anchors[i] = s['palms'][i]; startR[i] = s['palm_R'][i]
            events.append(dict(t=step*.02,env=i,phase=int(phase[i])))
        roll = s['roll']; rr = torch.zeros_like(s['R']); rr[:,0,0] = 1.
        rr[:,1,1] = rr[:,2,2] = torch.cos(roll)
        rr[:,1,2] = -torch.sin(roll); rr[:,2,1] = torch.sin(roll)
        for i,kin in enumerate(env.arms):
            local = s['pos'].new_tensor([0., .340 if i == 0 else -.350, .0725]).repeat(env.num_envs,1)
            if i == 0:
                local[:, 1] = torch.where(phase == 0, .355, torch.where(phase <= 2, .375, .340))
                local[:, 2] = torch.where(phase <= 1, .120, .0725)
            center = s['pos'].clone(); center[:,0] = initial['pos'][:,0]
            desired = center+(rr@local[...,None]).squeeze(-1)
            desired_R = rr@hook[i]
            if i == 1:
                drop = .045*smooth(age/ .8)
                drop = torch.where(phase == 0, drop, .045)
                desired[:,2] = s['height']+.135-drop
            else:
                left_trim += torch.where(phase >= 3, .012*.02*(.12*s['weight']-s['bottom_load'][:,0]), 0.)
                left_trim.clamp_(-.020,.010)
                desired[:,2] += left_trim
            duration = torch.where(phase == 0,1.0,torch.where(phase == 1,.4,torch.where(phase == 2,.8,1.)))
            blend = smooth(age/duration)
            goal = anchors[:,i]*(1-blend[:,None])+desired*blend[:,None]
            # The reference hook orientation is already nearly aligned; use
            # continuous orthogonal projection for smooth physical motion.
            U,_,V = torch.linalg.svd((1-blend[:,None,None])*startR[:,i]+blend[:,None,None]*desired_R)
            rot = U@V; U[:,:,-1] *= torch.linalg.det(rot)[:,None]; rot = U@V
            freeze = phase >= 4
            goal = torch.where(freeze[:,None], anchors[:,i], goal)
            rot = torch.where(freeze[:,None,None], startR[:,i], rot)
            sl = slice(i*13,i*13+7)
            qgoal,error = kin.solve(command[:,sl],goal,rot,iterations=10,
                                    rotation_weight=torch.full((env.num_envs,),.15,device=env.device))
            # Preserve the motor-side elastic preload at hold. Re-solving to
            # the measured palm pose would silently discard its load offset.
            qgoal = torch.where(freeze[:,None],command[:,sl],qgoal)
            delta = qgoal-command[:,sl]
            rate = (.8*.02/delta.abs().clamp_min(1e-9)).amin(-1).clamp_max(1.)
            command[:,sl] += delta*rate[:,None]
            hand = command.new_tensor([.052,.0222,.30,.30,.30,.30] if i == 0 else [.052,.0222,.55,.55,.55,.55]).repeat(env.num_envs,1)
            if i == 0: hand[:,2:] = torch.where((phase >= 2)[:,None], .55, .30)
            command[:,i*13+7:i*13+13] = hand
        obs,reward,done,info = env.step(command/env.scale, auto_reset=False)
        age += .02
        ever_open |= env.opened; passed |= info['success']; dwell_max = torch.maximum(dwell_max,env.dwell)
        row=dict(t=(step+1)*.02,phase=phase.tolist(),opened=env.opened.tolist(),success=info['success'].tolist(),
                 reward=reward.tolist(),terms={k:v.tolist() for k,v in info['terms'].items()},**summarize(info['state']))
        trace.append(row)
        if step % 50 == 0:
            print('PROBE',step,'phase',phase[:4].tolist(),'mean_gap',float(info['state']['left_gap'].mean()),
                  'mean_bottom',info['state']['bottom_load'].mean(0).tolist(),'passes',int(passed.sum()),flush=True)
        if passed.all() or info['failed'].any() or (info['state']['hand_table_force'].sum(-1)>100.).any():
            break
    (output/'trace.json').write_text(json.dumps(trace)+'\n')
    terms = {name:torch.tensor([r['terms'][name] for r in trace]) for name in ('object','insertion','contact','stable')}
    balance = {k:dict(mean=float(v.mean()),std=float(v.std()),max=float(v.max())) for k,v in terms.items()}
    receipt=dict(initial_passes=int(valid.sum()),count=env.num_envs,natural_opened=int(ever_open.sum()),
                 successes=int(passed.sum()),max_dwell=dwell_max.tolist(),box_state_writes=len(no_box_writes),
                 term_balance=balance)
    (output/'validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('VALIDATION',json.dumps(receipt),flush=True)
    return receipt
