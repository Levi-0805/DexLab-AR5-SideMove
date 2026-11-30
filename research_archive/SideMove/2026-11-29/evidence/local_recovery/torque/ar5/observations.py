"""Public 150-float interface: same packer for simulation and deployment.

All positions are metres in the robot installation frame; quaternions wxyz.
Inputs: encoder feedback and its preceding sample, known command history,
FoundationPose estimate, configured goal, estimate age and validity.
No contact forces, simulator velocity, mass, palm/tip state or hidden C state.
"""
import torch
OBSERVATION_DIM = 150

def rotation6d(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w,x,y,z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),
                        2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)), -1)

def pack_observation(q, previous_q, command, filtered_command, previous_action,
                     object_position, object_quaternion, goal_position,
                     goal_quaternion, age_s, valid):
    value = torch.cat((q, previous_q, command, filtered_command, previous_action,
        object_position, rotation6d(object_quaternion), goal_position,
        rotation6d(goal_quaternion), age_s[:, None], valid[:, None]), -1)
    if value.shape[-1] != OBSERVATION_DIM:
        raise ValueError(f'Expected {OBSERVATION_DIM} deploy features, got {value.shape}')
    return value
