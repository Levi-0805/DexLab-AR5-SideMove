import torch
from ar5.tasks.side_move.joint.native_domains import resample_domains
from ar5.tasks.side_move.joint.state import unpack


def test_domain_resampling_keeps_contact_state_and_source_provenance():
    torch.manual_seed(812)
    states = torch.arange(3*144, dtype=torch.float32).reshape(3, 144)
    original = states.clone()
    indices = torch.tensor([21, 42, 91])
    rows, sources = resample_domains(states, indices, 200)
    columns = {int(v): k for k, v in enumerate(indices)}
    for row, source in zip(rows, sources):
        torch.testing.assert_close(row[:-6], states[columns[int(source)], :-6])
    dr = unpack(rows)['dr']
    low = torch.tensor([.85, .28, .90, .90, .30, .25])
    high = torch.tensor([1.15, .42, 1.10, 1.10, .40, .35])
    assert ((dr >= low) & (dr <= high)).all()
    assert dr.unique(dim=0).shape[0] == 200
    torch.testing.assert_close(states, original)
