"""Native Stage3 replay and explicitly labelled contact counterfactuals."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--eval-bank', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=128)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--start-state', type=Path)
    p.add_argument('--inward-mm', type=float, default=0.)
    p.add_argument('--ignore-thumb', choices=('none', 'left', 'right', 'both', 'proximal', 'distal'), default='none')
    p.add_argument('--independent-physics', action='store_true', help='Disable physics replication for a matched collision-filter control.')
    p.add_argument('--stochastic', action='store_true')
    p.add_argument('--thumb-sweep', action='store_true', help='Diagnostic motor-command grid; requires --start-state and 192 environments.')
    p.add_argument('--video', action='store_true')
    p.add_argument('--no-mesh', action='store_true', help=argparse.SUPPRESS)  # Archived-command compatibility.
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    if (a.inward_mm or a.thumb_sweep) and not a.start_state:
        p.error('Motor interventions require --start-state')
    if a.video and (a.start_state or a.ignore_thumb != 'none' or a.inward_mm or a.thumb_sweep):
        p.error('Video export is reserved for unmodified policy rollouts')
    a.enable_cameras = a.enable_cameras or a.video
    a.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(a)
    status = 0
    try:
        run(a)
    except BaseException:
        import traceback
        traceback.print_exc()
        status = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)


def patch_thumb_filters(kind, independent=False):
    if kind == 'none' and not independent:
        return
    from ar5.tasks.side_move.stage1_probe import scene, env
    text = inspect.getsource(scene.build)
    sides = ('L',) if kind == 'left' else ('R',) if kind in ('right', 'proximal', 'distal') else ('L', 'R')
    parts = ('Link0', 'Link1') if kind == 'proximal' else ('Link13', 'Link14') if kind == 'distal' else ('Link0', 'Link1', 'Link13', 'Link14')
    scene._audit_filtered_parts = [] if kind == 'none' else [(s, p) for s in sides for p in parts]
    text = text.replace('replicate_physics=True', 'replicate_physics=False')
    addition = """    import omni.usd
    from pxr import UsdPhysics
    audit_stage = omni.usd.get_context().get_stage()
    for audit_i in range(num_envs):
        audit_box = audit_stage.GetPrimAtPath(f'/World/envs/env_{audit_i}/Box')
        audit_relation = UsdPhysics.FilteredPairsAPI.Apply(audit_box).CreateFilteredPairsRel()
        for audit_side, audit_part in _audit_filtered_parts:
            audit_relation.AddTarget(f'/World/envs/env_{audit_i}/Robot/{audit_side}_B06_{audit_part}')
"""
    text = text.replace('    context.reset()', addition+'    context.reset()')
    exec(text, scene.__dict__)
    env.build = scene.build


class Video:
    def __init__(self, env, out, iteration):
        import numpy as np
        import imageio.v2 as iio
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom, Gf
        self.env, self.np, self.out, self.iteration = env, np, out, iteration
        self.annotators = []
        stage = omni.usd.get_context().get_stage()
        origin = env.scene.env_origins[0].cpu().numpy()
        views = [((1.35, -.95, 1.15), (.30, -.16, .65)),
                 ((.68, -.88, .66), (.30, -.48, .66)),
                 ((.75, .62, .88), (.30, .17, .67))]
        for i, (eye, target) in enumerate(views):
            path = f'/World/ReplayCamera{i}'
            cam = UsdGeom.Camera.Define(stage, path)
            cam.CreateFocalLengthAttr(24.)
            cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 20.))
            env.sim.set_camera_view(np.asarray(eye)+origin, np.asarray(target)+origin, path)
            product = rep.create.render_product(path, (640, 400))
            ann = rep.AnnotatorRegistry.get_annotator('rgb', device='cpu')
            ann.attach([product])
            self.annotators.append(ann)
        self.writer = iio.get_writer(str(out/f'policy-u{iteration}.mp4'), fps=25, codec='libx264', quality=8,
                                     ffmpeg_params=['-threads', '1', '-movflags', '+faststart'])
        before = env.box.root_physx_view.get_transforms().clone()
        for _ in range(10):
            env.sim.render()
        assert before.equal(env.box.root_physx_view.get_transforms())

    def add(self, step, s, raw, thumb):
        from PIL import Image, ImageDraw
        before = self.env.box.root_physx_view.get_transforms().clone()
        self.env.sim.render()
        assert before.equal(self.env.box.root_physx_view.get_transforms())
        frame = Image.new('RGB', (1920, 496), '#101820')
        d = ImageDraw.Draw(frame)
        for i, ann in enumerate(self.annotators):
            frame.paste(Image.fromarray(self.np.asarray(ann.get_data())[..., :3]), (640*i, 24))
        for i, title in enumerate(('Full robot', 'Right hand / thumb', 'Left hand / thumb')):
            d.text((640*i+8, 4), title, fill='white')
        p = s['palm_load'][0].tolist()
        d.text((12, 430), f'Native U{self.iteration} policy, t={(step+1)*.02:.2f}s | palm L/R={p[0]:.3f}/{p[1]:.3f} N | raw palm={raw[0].tolist()}', fill='white')
        d.text((12, 452), f'thumb side L/R={thumb[0].tolist()} N | bottom L/R={s["bottom_load"][0].tolist()} N | clearance={float(s["clearance"][0])*1000:.1f} mm', fill='white')
        d.text((12, 474), 'Real policy dynamics; exact Stage2 endpoint; no object assistance or autoreset.', fill='#ffca73')
        self.writer.append_data(self.np.asarray(frame))
        if step in (0, 98, 198, 298, 398):
            frame.save(self.out/f'frame-{step+1:03d}.png')

    def close(self):
        self.writer.close()


def run(a):
    import torch
    from ar5.tasks.side_move.stage3_probe_v3.bank import load_bank
    from ar5.tasks.side_move.stage3_probe_v3.ppo import ActorCritic
    from ar5.tasks.side_move.stage1_probe.scene import HAND_BODIES, contact_points
    from ar5.tasks.side_move.stage3_probe_v3 import logic
    torch.set_num_threads(4)
    torch.manual_seed(20361114)
    patch_thumb_filters(a.ignore_thumb, a.independent_physics)
    from ar5.tasks.side_move.stage3_probe_v3.env import Stage3Env
    bank, heldout = load_bank(a.bank), load_bank(a.eval_bank, 1)
    env = Stage3Env(num_envs=a.num_envs, bank=bank)
    model = ActorCritic(env.observation_dim, env.ready/env.scale, env.initial_std).to(env.device)
    payload = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
    assert payload['manifest']['recipe'] == 's3-v3'
    model.load_state_dict(payload['model'])
    model.noise_ceiling_factor = payload['noise_ceiling_factor']
    model.eval()
    env.bank = heldout['states']
    env.endpoint_states = env.bank
    env.endpoint_payload = heldout
    obs = env.reset_from_indices(torch.arange(env.num_envs))
    if a.start_state:
        start = torch.load(a.start_state, map_location='cpu', weights_only=False)
        if a.thumb_sweep and env.num_envs != 192:
            raise ValueError('Thumb sweep uses 24 groups of the same eight measured states')
        take = torch.arange(env.num_envs) % (8 if a.thumb_sweep else len(start['states']['q']))
        env.restore({k:v[take] for k,v in start['states'].items()}, torch.arange(env.num_envs, device=env.device))
        env.sim.forward()
        env.scene.update(env.physics_dt)
        for name, value in start['reference'].items():
            getattr(env, name)[:] = value[take].to(env.device)
        obs = env.observation()
    command = env.targets.clone()
    fixed = command.clone()
    if a.thumb_sweep:
        if not a.start_state:
            raise ValueError('Thumb sweep requires a restored late policy state')
        group = torch.arange(env.num_envs, device=env.device)//8
        j0 = fixed.new_tensor([0., .15, .35, .65, .95, 1.25])[group//4]
        j1 = fixed.new_tensor([0., .30, .60, .8726646259971648])[group%4]
        fixed[:, 7] = fixed[:, 20] = j0
        fixed[:, 8] = fixed[:, 21] = j1
    if a.inward_mm:
        s = env.state()
        for side, kin in enumerate(env.arms):
            sl = slice(side*13, side*13+7)
            T, _ = kin.fk_jac(command[:, sl])
            sign = -1 if side == 0 else 1
            goal = T[:, :3, 3]+sign*a.inward_mm*.001*s['R'][:, :, 1]
            fixed[:, sl], _ = kin.solve(command[:, sl], goal, T[:, :3, :3], iterations=80)
    writes = []

    def forbid(*args, **kwargs):
        writes.append(True)
        raise RuntimeError('Object writes forbidden after initial restoration')

    for name in ('write_root_pose_to_sim', 'write_root_state_to_sim', 'write_root_velocity_to_sim', 'set_external_force_and_torque'):
        setattr(env.box, name, forbid)
    video = Video(env, a.output, payload['iteration']) if a.video else None
    records, geometry_records, trace = [], [], []
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    successes = torch.zeros_like(alive)
    failures = torch.zeros_like(alive)
    for step in range(a.steps):
        with torch.no_grad():
            if a.start_state:
                u = min(1., (step+1)/30.)
                action = (command+(fixed-command)*(u*u*(3-2*u)))/env.scale
            else:
                dist = model.distribution(obs)
                action = dist.sample() if a.stochastic else dist.mean
            obs, reward, done, info = env.step(action, auto_reset=False)
            s = info['state']
            vectors = env.scene['box_contact'].data.force_matrix_w[:, 0, :34]
            local = torch.einsum('nfi,nij->nfj', vectors, s['R']).reshape(env.num_envs, 2, 17, 3)
            wall = (-local[..., 1]*local.new_tensor([1., -1.])[None, :, None]).clamp_min(0.)
            raw_palm = vectors[:, [0, 17]].norm(dim=-1)
            row = dict(t=torch.full_like(s['clearance'], (step+1)*.02), alive=alive.clone(),
                       palm=s['palm_load'], raw_palm=raw_palm, thumb_wall=s['thumb_wall'], bottom=s['bottom_load'],
                       wall_by_body=wall, vertical_by_body=local[..., 2], norm_by_body=vectors.norm(dim=-1).reshape(env.num_envs, 2, 17),
                       gap=s['palm_gap'], reach=s['reach'], thumb_proxy=s['thumb_clearance'], normal_error=s['hand_orientation_error'],
                       clearance=s['clearance'], height_gain=s['height_gain'], speed=s['speed'], spin=s['spin'],
                       body_force=s['body_force'], platform_load=s['platform_load'], wrist_margin=s['wrist_margin'],
                       q=env.robot.data.joint_pos[:, env.ids], target=env.targets,
                       clipping=(action*env.scale-env.targets).abs(), reward=reward,
                       gate=logic.success_gate(s), **{f'term_{k}':v for k,v in info['terms'].items()})
            records.append({k:v.detach().cpu() for k,v in row.items()})
            if step % 5 == 0 or step == a.steps-1:
                target_T = [kin.fk_jac(env.targets[:, i*13:i*13+7])[0] for i, kin in enumerate(env.arms)]
                target_pos = torch.stack([T[:, :3, 3] for T in target_T], 1)
                target_R = torch.stack([T[:, :3, :3] for T in target_T], 1)
                target_geometry = logic.geometry(s['pos'], s['R'], target_pos, target_R)
                geometry_row = dict(t=(step+1)*.02, motor_guide_gap=target_geometry[2].cpu(), actual_guide_gap=s['palm_gap'].cpu())
                geometry_records.append(geometry_row)
            if step in (0, 49, 99, 199, 299, a.steps-1):
                points, force = contact_points(env.scene['box_contact'], env.num_envs, env.physics_dt)
                xyz = torch.einsum('nfki,nij->nfkj', points-env.box.data.root_pos_w[:, None, None], s['R'])
                contacts = []
                for j in range(34):
                    valid = force[0, j].norm(dim=-1) > .10
                    if valid.any():
                        contacts.append(dict(side='L' if j<17 else 'R', part=HAND_BODIES[j%17],
                                             positions_box=xyz[0,j,valid].tolist(), forces_world=force[0,j,valid].tolist()))
                trace.append(dict(t=(step+1)*.02, box=s['pos'][0].tolist(), palms=s['palms'][0].tolist(),
                                  palm_R=s['palm_R'][0].tolist(), contacts=contacts))
            if step == min(299, a.steps-1):
                torch.save(dict(states=env.capture(torch.arange(env.num_envs, device=env.device)),
                                reference={k:getattr(env,k).cpu() for k in ('start_pos','goal_pos','start_yaw')}), a.output/'late-state.pt')
            successes |= alive & info['success']
            failures |= alive & info['failed']
            alive &= ~done
            if video and step % 2 == 0:
                video.add(step, s, raw_palm, s['thumb_wall'])
            env.completed.clear()
    if video:
        video.close()
    arrays = {k:torch.stack([row[k] for row in records]) for k in records[0]}
    torch.save(arrays, a.output/'measurements.pt')
    torch.save(geometry_records, a.output/'geometry-measurements.pt')
    (a.output/'contact-trace.json').write_text(json.dumps(trace, indent=2)+'\n')
    use = arrays['alive'] & (arrays['t'] >= (4. if not a.start_state else .8))
    def summarize(mask):
        if not mask.any():
            return dict(samples=0)
        return dict(samples=int(mask.sum()), **{k:dict(mean=v[mask].float().mean(0).tolist(), min=v[mask].float().amin(0).tolist(),
                      max=v[mask].float().amax(0).tolist()) for k,v in arrays.items() if k not in ('alive','t')})
    summary = summarize(use)
    report = dict(checkpoint_iteration=payload['iteration'], checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                  num_envs=env.num_envs, steps=a.steps, successes=int(successes.sum()), failures=int(failures.sum()),
                  real_policy_rollout=a.start_state is None and a.ignore_thumb=='none' and not a.thumb_sweep and not a.inward_mm, ignored_thumb=a.ignore_thumb,
                  inward_mm=a.inward_mm, stochastic=a.stochastic, thumb_sweep=a.thumb_sweep, object_write_attempts=len(writes),
                  late=summary, early=summarize(arrays['alive'] & (arrays['t'] <= .30)),
                  all_valid=summarize(arrays['alive']), body_names=HAND_BODIES, independent_physics=a.independent_physics or a.ignore_thumb!='none',
                  geometry_scope='Palm guide points only; guide gaps are not collider clearances or contact certificates.')
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('REPLAY', json.dumps({k:report[k] for k in ('checkpoint_iteration','num_envs','successes','failures','ignored_thumb','inward_mm')}), flush=True)


if __name__ == '__main__':
    main()
