"""Complete physical handoffs; positions are environment-local, quaternions wxyz."""
import torch

WIDTHS = dict(q=46, qd=46, target=26, box=13, table=7, dr=6)
STATE_DIM = sum(WIDTHS.values())
STAGE_NAMES = ('push_receive', 'open_insert', 'lift', 'hold')
DWELL = (15,15,25,150)
SECONDS = (12.,8.,8.,8.)


def pack(states):
    return torch.cat([states[k] for k in WIDTHS],-1)


def unpack(states):
    if states.shape[-1] != STATE_DIM:
        raise ValueError('Expected q46/qd46/target26/box13/table7/DR6')
    return dict(zip(WIDTHS,states.split(list(WIDTHS.values()),-1)))


def joint_permutation(source_names, sim_names):
    if (len(source_names) != WIDTHS['q'] or len(sim_names) != WIDTHS['q']
            or len(set(source_names)) != WIDTHS['q'] or set(source_names) != set(sim_names)):
        raise ValueError('Reset bank and articulation must contain the same 46 named joints')
    columns = {name: index for index, name in enumerate(source_names)}
    return [columns[name] for name in sim_names]


def reorder_joints(states, permutation):
    fields = unpack(states)
    fields['q'] = fields['q'][..., permutation]
    fields['qd'] = fields['qd'][..., permutation]
    return pack(fields)


def capture(base, ids):
    """One GPU-to-CPU transfer; never edit the captured physical state."""
    box=base.box.data.root_state_w[ids].clone()
    table=base.table.data.root_state_w[ids,:7].clone()
    box[:,:3]-=base.scene.env_origins[ids]
    table[:,:3]-=base.scene.env_origins[ids]
    return pack(dict(q=base.robot.data.joint_pos[ids],qd=base.robot.data.joint_vel[ids],
        target=base.targets[ids],box=box,table=table,dr=base.dr[ids])).detach().cpu()
