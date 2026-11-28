"""Box-conditioned pusher, table-conditioned receiver, continuous-branch IK."""
import copy
import torch
from ..joint.state import unpack, pack
from .domain import yaw_rotation
from .workspace import set_workspace_domain as set_box_domain


def solve_workspace_pregrasp(base, source, offsets, table, center, attempts=5):
    device = base.device
    old = unpack(source.to(device))
    fields = set_box_domain(old, offsets, table, center)
    n = len(source)
    # Obtain the true measured source orientations without a quaternion convention change.
    q = old['box'][:, 3:7]
    w, x, y, z = q.unbind(-1)
    R = q.new_empty(n, 3, 3)
    R[:, 0, 0]=1-2*(y*y+z*z); R[:, 0, 1]=2*(x*y-z*w); R[:, 0, 2]=2*(x*z+y*w)
    R[:, 1, 0]=2*(x*y+z*w); R[:, 1, 1]=1-2*(x*x+z*z); R[:, 1, 2]=2*(y*z-x*w)
    R[:, 2, 0]=2*(x*z-y*w); R[:, 2, 1]=2*(y*z+x*w); R[:, 2, 2]=1-2*(x*x+y*y)
    D = yaw_rotation(torch.deg2rad(offsets[:, 2].to(device)))@R.transpose(1, 2)
    all_valid = torch.ones(n, dtype=torch.bool, device=device)
    reports = []
    for side, source_kin in enumerate(base.arms):
        kin = copy.copy(source_kin)
        # Native drives use supplier limits, unlike the historical 5-degree
        # explicit-servo inset. The optimization retains 0.01+0.015 rad margin.
        kin.lower = base.servo.low[side*7:(side+1)*7]+.01
        kin.upper = base.servo.high[side*7:(side+1)*7]-.01
        ids = base.arm_ids[side*7:(side+1)*7]
        columns = base.arm_columns[side*7:(side+1)*7]
        seed = old['q'][:, ids]
        T, _ = kin.fk_jac(seed)
        position = fields['box'][:, :3]+(D@(T[:, :3, 3]-old['box'][:, :3])[..., None]).squeeze(-1)
        rotation = D@T[:, :3, :3]
        if side == 1:
            # Receiver waits outside the TABLE, rather than entering it with the box.
            waiting_y = fields['table'][:, 1]+T[:, 1, 3]-old['table'][:, 1]
            position[:, 1] = torch.minimum(position[:, 1], waiting_y)
            # Push aligns the box to the existing receiving corridor: the
            # waiting receiver need not chase its initial lateral displacement.
            position[:, 0] = fields['table'][:, 0]+T[:, 0, 3]-old['table'][:, 0]
            position[:, 2] = fields['table'][:, 2]+T[:, 2, 3]-old['table'][:, 2]
            rotation = T[:, :3, :3].clone()
        best = seed.clone(); score = seed.new_full((n,), -torch.inf)
        best_error = seed.new_full((n,), torch.inf); best_margin = -best_error.clone()
        best_family = torch.full((n,), -1, dtype=torch.long, device=device)
        for j in range(attempts):
            family = min(2, j//2) if side == 0 else 0
            trial_position, trial_rotation = position.clone(), rotation
            if family:
                # A pushing contact need not occupy the center of the long
                # side or rotate the wrist by the full box yaw at initialization.
                yaw=torch.deg2rad(offsets[:,2].to(device))
                desired_x=fields['table'][:,0]+T[:,0,3]-old['table'][:,0]
                along=((desired_x-position[:,0])/yaw.cos().clamp_min(.8)).clamp(-.08,.08)
                trial_position[:,0]+=along*yaw.cos();trial_position[:,1]+=along*yaw.sin()
                trial_rotation=yaw_rotation(yaw*(.5 if family==1 else 0.))@R.transpose(1,2)@T[:,:3,:3]
            initial = seed.clone()
            if j%2:
                # Local branch alternatives; never randomize to an unrelated wrist wrap.
                initial[:, (j-1) % 7] += .25*(1 if j % 2 else -1)
            initial.clamp_(kin.lower, kin.upper)
            candidate, error = kin.solve(initial, trial_position, trial_rotation, iterations=120,
                                         rotation_weight=seed.new_full((n,), .4))
            actual, _ = kin.fk_jac(candidate)
            angle = (actual[:, :3, :3]-trial_rotation).square().sum((1, 2)).sqrt()
            margin = torch.minimum(candidate-kin.lower, kin.upper-candidate).amin(-1)
            branch_ok = (candidate-seed).abs().amax(-1) < 1.2
            valid = (error < .001)&(angle < .01)&(margin > .015)&branch_ok
            value = margin-.015*(candidate-seed).square().sum(-1)-.015*family
            choose = valid&(value > score)
            best[choose] = candidate[choose]; score[choose] = value[choose]
            best_error[choose] = error[choose]; best_margin[choose] = margin[choose]
            best_family[choose] = family
        valid = torch.isfinite(score)
        all_valid &= valid
        fields['q'][:, ids] = best
        # Preserve the source native motor error, not Torque's different hand preload.
        preload = (old['target'][:, columns]-seed).clamp(-.08, .08)
        fields['target'][:, columns] = best+preload
        reports.append(dict(valid=valid.cpu(),position_error=best_error.cpu(),margin=best_margin.cpu(),family=best_family.cpu()))
    return pack(fields).cpu(), all_valid.cpu(), reports


def original_start_gate(s):
    return ((s['body_force'] < 2)&(s['arm_table_force'] < 2)
            &(s['hand_table_force'].sum(-1) < 3)&(s['speed'] < .15)
            &(s['spin'] < 1)&(s['tilt'] < .4)
            &(s['platform_load'] > .5*s['weight'])&(s['com_edge'] < -.10))
