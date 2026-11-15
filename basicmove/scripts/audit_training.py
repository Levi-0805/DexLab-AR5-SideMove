"""Inspect control call paths without importing Isaac Lab, torch, or robot SDKs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def function_calls(relative, class_name, method):
    path = ROOT / relative
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)}


def main():
    small = "ar5/tasks/small_box_holding.py"
    stage = "ar5/tasks/side_move/stage1_probe/env.py"
    joint = "ar5/tasks/side_move/joint/env.py"
    small_tree = ast.parse((ROOT / small).read_text())
    small_class = next(n.name for n in small_tree.body if isinstance(n, ast.ClassDef)
                       and any(isinstance(m, ast.FunctionDef) and m.name == "_apply_action" for m in n.body))
    required = {
        "self.robot.root_physx_view.get_gravity_compensation_forces",
        "self.robot.set_joint_effort_target",
        "gravity_feedforward",
    }
    checks = {
        "small_box_gravity_calls": required <= function_calls(small, small_class, "_apply_action"),
        "stage1_physics_gravity_calls": required <= function_calls(stage, "Stage1Env", "physics"),
        "joint_constructs_stage1": "Stage1Env" in function_calls(joint, "JointEnv", "__init__"),
        "joint_advances_stage1_physics": "b.physics" in function_calls(joint, "JointEnv", "advance"),
    }
    spec = json.loads((ROOT / "assets/AR5/joint_config.json").read_text())
    arms = {}
    for side in ("L", "R"):
        joints = [j for j in spec["active_joints"] if j["name"] in {f"{side}_joint{i}" for i in range(1, 8)}]
        arms[side] = {field: [j[field] for j in joints] for field in ("name", "kp", "kd", "effort")}
    files = [small, stage, joint, "ar5/control.py", "assets/AR5/joint_config.json"]
    result = {
        "scope": "Static source audit only; no simulation, checkpoint, or hardware execution",
        "worktree_head_at_audit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "checks": checks,
        "files_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
        "configured_simulation_arm_parameters_not_hardware_specifications": arms,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
