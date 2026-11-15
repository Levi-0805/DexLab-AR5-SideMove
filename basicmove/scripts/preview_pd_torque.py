"""Offline arithmetic for the SDK torque convention; never connects to a robot.

The compensation arrays are hypothetical estimates, not AR5 model parameters.
Outputs precede filtering, saturation, torque-rate limits, and motor dynamics.
"""
import argparse
import json
import math
from pathlib import Path


FIELDS = (
    "q_rad", "dq_rad_s", "q_ref_rad", "dq_ref_rad_s",
    "kp_nm_per_rad", "kd_nm_s_per_rad",
    "gravity_estimate_nm", "friction_estimate_nm",
)


def preview(case):
    """Return a seven-axis algebraic comparison, not executable motor commands."""
    if not isinstance(case, dict) or set(case) - set(FIELDS) - {"note"}:
        raise ValueError("Expected an object containing the documented input fields")
    values = {}
    for field in FIELDS:
        row = case.get(field)
        if not isinstance(row, list) or len(row) != 7:
            raise ValueError(f"{field} must contain exactly seven numbers")
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in row):
            raise ValueError(f"{field} must contain numbers, not strings or booleans")
        try:
            row = [float(x) for x in row]
        except OverflowError as error:
            raise ValueError(f"{field} is outside the floating point range") from error
        if not all(math.isfinite(x) for x in row):
            raise ValueError(f"{field} must contain finite numbers")
        values[field] = row
    for field in ("kp_nm_per_rad", "kd_nm_s_per_rad"):
        if any(x < 0 for x in values[field]):
            raise ValueError(f"{field} must be nonnegative")
    q, dq, qr, dqr, kp, kd, gravity, friction = (values[k] for k in FIELDS)
    pd = [kp[i] * (qr[i] - q[i]) + kd[i] * (dqr[i] - dq[i]) for i in range(7)]
    result = {
        "sim_pd_plus_gravity_nm": [pd[i] + gravity[i] for i in range(7)],
        "sdk_pd_residual_nm": pd,
        "estimated_total_with_controller_compensation_nm": [
            pd[i] + gravity[i] + friction[i] for i in range(7)
        ],
        "estimated_total_if_gravity_is_also_sent_nm": [
            pd[i] + 2 * gravity[i] + friction[i] for i in range(7)
        ],
        "extra_torque_from_double_gravity_nm": gravity,
    }
    if not all(math.isfinite(x) for row in result.values() for x in row):
        raise ValueError("Torque calculation overflowed")
    return {
        "scope": "Offline algebra only; no limits, filtering, dynamics, or robot connection",
        "inputs": values,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path,
                        help="Seven-axis sample; see basicmove/examples/pd_torque.json")
    args = parser.parse_args()
    try:
        result = preview(json.loads(args.input_json.read_text()))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
