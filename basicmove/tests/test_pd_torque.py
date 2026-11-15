"""Behavior checks for the offline compensation comparison, no SDK or torch."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from preview_pd_torque import preview


class TorqueConventionTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "examples/pd_torque.json").read_text())

    def test_double_gravity_has_an_observable_extra_term(self):
        result = preview(self.case)
        self.assertAlmostEqual(result["sdk_pd_residual_nm"][0], 1)
        self.assertAlmostEqual(result["estimated_total_with_controller_compensation_nm"][0], 4.1)
        self.assertAlmostEqual(result["estimated_total_if_gravity_is_also_sent_nm"][0], 7.1)
        self.assertAlmostEqual(result["sim_pd_plus_gravity_nm"][0], 4)
        self.assertEqual(self.case["q_rad"], [0] * 7)

    def test_zero_pd_does_not_mean_zero_actuator_torque(self):
        self.case["q_ref_rad"] = self.case["q_rad"].copy()
        result = preview(self.case)
        self.assertEqual(result["sdk_pd_residual_nm"], [0] * 7)
        self.assertAlmostEqual(result["estimated_total_with_controller_compensation_nm"][0], 3.1)

    def test_motion_damping_and_reference_velocity_are_different(self):
        self.case["dq_rad_s"][0] = .2
        self.assertAlmostEqual(preview(self.case)["sdk_pd_residual_nm"][0], .6)
        self.case["dq_ref_rad_s"][0] = .2
        self.assertAlmostEqual(preview(self.case)["sdk_pd_residual_nm"][0], 1)

    def test_rejects_dimensions_types_and_nonfinite_inputs(self):
        for value in ([0] * 6, [0] * 26, ["0"] * 7, [True] * 7,
                      [float("nan")] * 7, [float("inf")] * 7):
            with self.subTest(value=value), self.assertRaises(ValueError):
                case = copy.deepcopy(self.case)
                case["q_rad"] = value
                preview(case)
        with self.assertRaises(ValueError):
            preview({**self.case, "q_deg": [0] * 7})

    def test_requires_all_fields_and_nonnegative_gains(self):
        for key in self.case.keys() - {"note"}:
            case = copy.deepcopy(self.case)
            del case[key]
            with self.subTest(field=key), self.assertRaises(ValueError):
                preview(case)
        for key in ("kp_nm_per_rad", "kd_nm_s_per_rad"):
            case = copy.deepcopy(self.case)
            case[key][0] = -1
            with self.subTest(field=key), self.assertRaises(ValueError):
                preview(case)

    def test_rejects_arithmetic_overflow(self):
        self.case["q_ref_rad"][0] = 1e308
        with self.assertRaises(ValueError):
            preview(self.case)


if __name__ == "__main__":
    unittest.main()
