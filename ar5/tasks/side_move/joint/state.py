"""Complete physical handoffs; positions are environment-local, quaternions wxyz."""
import torch
from ar5.robot_profile import LAB

WIDTHS = dict(q=46, qd=46, target=26, box=13, table=7, dr=6)
if LAB:
    WIDTHS['servo'] = 28
STATE_DIM = sum(WIDTHS.values())
STAGE_NAMES = ('push_receive', 'open_insert', 'lift', 'hold')
DWELL = (15,15,25,150)
SECONDS = (12.,8.,8.,8.)


def pack(states):
    return torch.cat([states[k] for k in WIDTHS],-1)


def unpack(states):
    if states.shape[-1] != STATE_DIM:
        raise ValueError(f'Expected state fields {WIDTHS}')
    return dict(zip(WIDTHS,states.split(list(WIDTHS.values()),-1)))


def capture(base, ids):
    """One GPU-to-CPU transfer; never edit the captured physical state."""
    box=base.box.data.root_state_w[ids].clone()
    table=base.table.data.root_state_w[ids,:7].clone()
    box[:,:3]-=base.scene.env_origins[ids]
    table[:,:3]-=base.scene.env_origins[ids]
    states = dict(q=base.robot.data.joint_pos[ids],qd=base.robot.data.joint_vel[ids],
                  target=base.targets[ids],box=box,table=table,dr=base.dr[ids])
    if LAB:
        states['servo'] = base.servo.capture(ids)
    return pack(states).detach().cpu()
