"""Fresh native domain proposals around physically measured contact states."""
import torch
from .state import pack, unpack


def resample_domains(states, source_indices, count):
    if not len(states) or len(states) != len(source_indices):
        raise ValueError('Measured states and original source indices must align')
    selected = torch.randint(len(states), (count,))
    fields = unpack(states[selected].clone())
    low = fields['dr'].new_tensor([.85, .28, .90, .90, .30, .25])
    width = fields['dr'].new_tensor([.30, .14, .20, .20, .10, .10])
    fields['dr'] = low + torch.rand_like(fields['dr']) * width
    return pack(fields), source_indices[selected]
