"""Exercise pooled contact reconstruction without starting the simulator."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def gather():
    source = Path(__file__).resolve().parents[1]/'ar5/tasks/side_move/stage1_probe/scene.py'
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'contact_points')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['contact_points']


def test_compound_contacts_keep_all_points_and_match_filtered_force_sign():
    # Two pooled pairs have 20 and 3 points; the latter's raw normal is reversed.
    points = torch.arange(69, dtype=torch.float32).reshape(23, 3)
    normals = torch.tensor([[0., 0., 1.]]).repeat(23, 1)
    counts = torch.tensor([20, 3])
    data = (torch.ones(23), points, normals, None, counts, torch.tensor([0, 20]))
    sensor = SimpleNamespace(
        contact_physx_view=SimpleNamespace(get_contact_data=lambda **kwargs: data),
        data=SimpleNamespace(force_matrix_w=torch.tensor([[[[0., 0., 20.], [0., 0., -3.]]]])))
    gathered, forces = gather()(sensor, 1, .005)
    assert gathered.shape == (1, 2, 20, 3)
    torch.testing.assert_close(gathered[0, 0], points[:20])
    torch.testing.assert_close(gathered[0, 1, :3], points[20:])
    torch.testing.assert_close(forces.sum(2), sensor.data.force_matrix_w[:, 0])
    assert not forces[0, 1, 3:].any()


def test_no_contacts_returns_zero_force():
    data = (torch.empty(0), torch.empty(0, 3), torch.empty(0, 3), None,
            torch.zeros(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32))
    sensor = SimpleNamespace(
        contact_physx_view=SimpleNamespace(get_contact_data=lambda **kwargs: data),
        data=SimpleNamespace(force_matrix_w=torch.zeros(1, 1, 2, 3)))
    _, forces = gather()(sensor, 1, .005)
    assert forces.shape == (1, 2, 16, 3)
    assert not forces.any()
