import json
import math
import xml.etree.ElementTree as ET

import pytest
import torch

from ar5.lab_control import ARM_NAMES, LAG_LIMIT, LabArmServo, SERVO_DT, SUBSTEPS
from ar5.lab_control import LabImplicitServo


@pytest.fixture
def servo(tmp_path):
    robot = ET.Element("robot", name="test_stand")
    ET.SubElement(robot, "link", name="column")
    for side, roll in (("L", -math.pi / 2), ("R", math.pi / 2)):
        base = f"{side}_base"
        ET.SubElement(robot, "link", name=base)
        mount = ET.SubElement(robot, "joint", name=f"{side}_mount", type="fixed")
        ET.SubElement(mount, "parent", link="column")
        ET.SubElement(mount, "child", link=base)
        ET.SubElement(mount, "origin", rpy=f"{roll} 0 0")
        for index in range(1, 8):
            child = f"{side}_arm_link{index}"
            link = ET.SubElement(robot, "link", name=child)
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value="1")
            ET.SubElement(inertial, "origin", xyz=".1 0 0")
            joint = ET.SubElement(robot, "joint", name=f"{side}_joint{index}", type="revolute")
            ET.SubElement(joint, "parent", link=base)
            ET.SubElement(joint, "child", link=child)
            ET.SubElement(joint, "axis", xyz="0 0 1")
            ET.SubElement(joint, "limit", lower="-2", upper="2", effort="10", velocity="3")
            base = child

        # The mounted hand assembly belongs to the same URDF and contributes no feedforward.
        hand = ET.SubElement(robot, "link", name=f"{side}_hand_flange")
        inertial = ET.SubElement(hand, "inertial")
        ET.SubElement(inertial, "mass", value="100")
        ET.SubElement(inertial, "origin", xyz=".2 0 0")
        mount = ET.SubElement(robot, "joint", name=f"{side}_flange", type="fixed")
        ET.SubElement(mount, "parent", link=base)
        ET.SubElement(mount, "child", link=hand.get("name"))

    model_path = tmp_path / "robot.urdf"
    ET.ElementTree(robot).write(model_path)
    report_path = tmp_path / "gains.json"
    report_path.write_text(json.dumps({
        "arms": ARM_NAMES,
        "profiles": {
            "warehouse": {"kp_nm_rad": [800] * 14, "kd_nm_s_rad": [10] * 14},
            "candidate": {"kp_nm_rad": [200] * 14, "kd_nm_s_rad": [1.5] * 14},
        },
    }))
    return LabArmServo(2, "cpu", model_path, report_path, max_speed=1.5, gain_profile="sidemove")


def test_native_reference_uses_four_substeps_and_does_not_emit_feedforward(servo,tmp_path):
    native=LabImplicitServo(2,'cpu',tmp_path/'robot.urdf',tmp_path/'gains.json',max_speed=1.5,gain_profile='sidemove')
    q=torch.zeros(2,14);ids=torch.arange(2)
    native.reset(ids,q);native.begin_tick(torch.ones_like(q))
    for _ in range(4):
        reference=native.substep(q,q)
    torch.testing.assert_close(reference,torch.full_like(q,.03))
    torch.testing.assert_close(native.gravity(q),torch.zeros_like(q))
    # The implicit recipe uses supplier limits (the explicit servo uses 5 deg).
    torch.testing.assert_close(native.low,torch.full((14,),-2.))
    saved=native.capture(ids).clone()
    native.reset(ids[:1],q[:1]+.2)
    torch.testing.assert_close(native.capture(ids[1:]),saved[1:])
    native.restore(ids,saved)
    torch.testing.assert_close(native.capture(ids),saved)


def test_bare_gravity_includes_mount_frames_and_excludes_hand_load(servo):
    q = torch.linspace(-.2, .2, 28).reshape(2, 2, 7)
    # Here the joint axes coincide and each body's world height is the sine of its accumulated angle.
    potential_grad = .1 * 9.81 * q.cumsum(dim=-1).cos()
    expected = potential_grad.flip(-1).cumsum(dim=-1).flip(-1)
    expected[:, 0] *= -1  # The left mount rotates the local y-axis into negative world z.
    torch.testing.assert_close(servo.gravity(q.flatten(1)), expected.flatten(1))


def test_position_and_effort_limits_hold_during_interpolation(servo):
    q = torch.zeros(2, 14)
    q[1] = servo.high - .002
    servo.reset(torch.arange(2), q)
    servo.begin_tick(torch.full_like(q, 10))
    previous = servo.reference.clone()
    effort = servo.user_torque.clone()
    for _ in range(6 * SUBSTEPS):
        total = servo.substep(q, torch.zeros_like(q))
        assert torch.all(servo.reference <= servo.high)
        assert torch.all((servo.reference - q).abs() <= LAG_LIMIT + 1e-6)
        assert torch.all(servo.reference - previous <= 1.5 * SERVO_DT + 1e-6)
        assert torch.all((servo.user_torque - effort).abs() <= servo.max_torque_delta + 1e-6)
        assert torch.all(total.abs() <= servo.effort_limit)
        previous, effort = servo.reference, servo.user_torque
    torch.testing.assert_close(servo.reference[1], servo.high)
    torch.testing.assert_close(servo.user_torque[0], servo.effort_limit)


def test_tick_boundary_snapshot_restores_only_selected_world(servo):
    q = torch.zeros((2, 14))
    servo.reset(torch.arange(2), q)
    servo.begin_tick(torch.full_like(q, .1))
    for _ in range(SUBSTEPS):
        servo.substep(q, torch.zeros_like(q))
    saved = servo.capture(torch.arange(2))

    ids = torch.tensor([1])
    servo.reset(ids, q[ids], kp_scale=torch.tensor([1.1]), kd_scale=torch.tensor([.9]))
    assert torch.count_nonzero(servo.capture(ids)) == 0
    torch.testing.assert_close(servo.kp[1], torch.full((14,), 1.1 * 800))
    torch.testing.assert_close(servo.kd[1], torch.full((14,), .9 * 3))
    torch.testing.assert_close(servo.capture(torch.tensor([0])), saved[:1])
    servo.restore(ids, saved[ids])
    torch.testing.assert_close(servo.capture(torch.arange(2)), saved)
