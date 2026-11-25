"""Native model, gravity, contact and explicit-servo checks for the lab port."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['AR5_ROBOT_PROFILE'] = 'dexgym-lab'
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bare', action='store_true')
p.add_argument('--num-envs', type=int, default=8)
p.add_argument('--controls', type=int, default=30)
p.add_argument('--output', type=Path, required=True)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
app = AppLauncher(a)
import torch
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from ar5.lab_model import ASSET, ARM_NAMES, BareGravity, PD_PROFILE
torch.set_num_threads(4)
torch.manual_seed(20261125)
a.output.parent.mkdir(parents=True, exist_ok=True)
result = {}
try:
    if a.bare:
        @configclass
        class Scene(InteractiveSceneCfg):
            robot = ArticulationCfg(prim_path='{ENV_REGEX_NS}/Robot',
                spawn=sim.UsdFileCfg(usd_path=str(ASSET/'generated/bare/robot.usd')),
                actuators={'arms':ImplicitActuatorCfg(joint_names_expr=ARM_NAMES, stiffness=0., damping=0., friction=0.)})
        context = sim.SimulationContext(sim.SimulationCfg(dt=.001, device=a.device))
        scene = InteractiveScene(Scene(num_envs=a.num_envs, env_spacing=3., replicate_physics=True))
        context.reset(); scene.reset()
        robot = scene['robot']
        ids = robot.find_joints(ARM_NAMES, preserve_order=True)[0]
        limits = robot.data.joint_pos_limits[0, ids]
        q = limits[:,0] + .1 + torch.rand(a.num_envs,14,device=a.device)*(limits[:,1]-limits[:,0]-.2)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids)
        scene.write_data_to_sim(); context.forward(); scene.update(.001)
        expected = robot.root_physx_view.get_gravity_compensation_forces()[:,ids]
        actual = BareGravity(a.device)(q)
        from ar5.lab_control import NativeBareGravity
        native_sum = NativeBareGravity(robot)(q)
        error = float((expected-actual).abs().max())
        result = dict(mode='bare_gravity', num_envs=a.num_envs, joint_count=robot.num_joints,
                      max_error_nm=error, native_sum_error_nm=float((expected-native_sum).abs().max()),
                      native_gravity=expected.cpu().tolist(), analytic_gravity=actual.cpu().tolist())
        assert error < .003, f'Bare gravity discrepancy: {error} N m'
        assert result['native_sum_error_nm'] < .003, result['native_sum_error_nm']
    else:
        from ar5.tasks.side_move.stage1_probe.env import Stage1Env
        from ar5.tasks.side_move.joint.env import JointEnv
        from ar5.tasks.side_move.joint.state import capture
        env = JointEnv(a.num_envs, a.device, 20261125)
        b = env.base
        ids = torch.arange(a.num_envs, device=a.device)
        q = b.robot.data.joint_pos[:,b.servo.ids]
        full = b.robot.root_physx_view.get_gravity_compensation_forces()[:,b.servo.ids]
        bare = b.servo.gravity(q)
        gravity_error=float((bare-BareGravity(a.device)(q)).abs().max())
        assert gravity_error<.003, gravity_error
        assert (full-bare).abs().max() > .05, 'Payload gravity has disappeared'
        native_kp = b.robot.data.joint_stiffness[:,b.servo.ids]
        native_kd = b.robot.data.joint_damping[:,b.servo.ids]
        assert native_kp.abs().max()==0 and native_kd.abs().max()==0, 'Double PD'
        fk_errors=[]
        for i, kin in enumerate(b.arms):
            T,_=kin.fk_jac(b.robot.data.joint_pos[:,b.ids[i*13:i*13+7]])
            pos=b.robot.data.body_pos_w[:,b.palm_ids[i]]-b.scene.env_origins
            fk_errors.append(float((T[:,:3,3]-pos).norm(dim=-1).max()))
        assert max(fk_errors)<.001, fk_errors
        before=capture(b,ids)
        env.enter(ids,(env.stage+1)%4)
        assert torch.equal(before,capture(b,ids)), 'Handoff changed physical/servo state'
        untouched=capture(b,ids[1:])
        b.reset(ids=ids[:1])
        assert torch.equal(untouched,capture(b,ids[1:])), 'Partial reset was not isolated'
        initial=b.state()
        for _ in range(a.controls):
            b.physics()
        state=b.state()
        assert torch.isfinite(b.robot.data.joint_pos).all()
        assert (b.servo.last_total.abs()<=b.servo.cap+1e-5).all()
        assert env.observation().shape == (a.num_envs,193)
        result=dict(mode='fitted_scene', num_envs=a.num_envs, joint_count=b.robot.num_joints,
            pd_profile=PD_PROFILE,host_kp=b.servo.kp.tolist(),host_kd=b.servo.kd.tolist(),
            joint_names=b.robot.joint_names, fk_position_error_m=fk_errors, controls=a.controls,
            observation_dim=193, physics_hz=1000, policy_hz=50, native_arm_pd_zero=True,
            initial_payload_gravity_nm=(full-bare).cpu().tolist(),
            native_bare_gravity_error_nm=gravity_error,
            handoff_preserved=True, partial_reset_isolated=True,
            saturation_ticks=b.servo.saturated.cpu().tolist(),
            max_target_error_rad=float((b.targets[:,b.servo.action_ids]-b.robot.data.joint_pos[:,b.servo.ids]).abs().max()),
            initial={k:initial[k].detach().cpu().tolist() for k in ('body_force','arm_table_force','hand_table_force','platform_load')},
            final={k:state[k].detach().cpu().tolist() for k in ('body_force','arm_table_force','hand_table_force','platform_load','speed','spin')})
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('LAB_VALIDATION', json.dumps(result),flush=True)
except BaseException:
    import traceback
    failure = traceback.format_exc()
    a.output.with_suffix('.error.txt').write_text(failure)
    print(failure, file=sys.stderr, flush=True)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
