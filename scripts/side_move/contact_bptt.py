"""SideMove contact-model experiment. See tasks/SideMove/JointTraining/SuperMimic."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('collect', 'fit', 'propose', 'evaluate', 'audit-data'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/SideMoveContactBPTT.json')
    p.add_argument('--checkpoint', type=Path, required=True, help='Original pure BPTT checkpoint')
    p.add_argument('--teacher', type=Path, help='Frozen PPO trajectory collector')
    p.add_argument('--data', type=Path, help='Persistent native trajectory archive')
    p.add_argument('--model', type=Path, help='Fitted dynamics checkpoint')
    p.add_argument('--candidate', type=Path, help='Proposed Open actor')
    p.add_argument(
        '--absolute-parent', action='store_true', help='Replay the original U4000 absolute targets'
    )
    p.add_argument(
        '--reference-control', choices=('absolute', 'bounded'), help='Frozen reference feasibility control'
    )
    p.add_argument(
        '--absolute-policy',
        action='store_true',
        help='Fit a matched actor step for the original absolute controller',
    )
    p.add_argument('--arm-step', type=float, help='Override arm slew in rad per 20-ms control')
    p.add_argument('--hand-step', type=float, help='Override hand slew in rad per 20-ms control')
    p.add_argument(
        '--contact-starts',
        action='store_true',
        help='Balance learner start states by bilateral contact and recent loss',
    )
    p.add_argument('--num-envs', type=int)
    p.add_argument('--steps', type=int)
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--bootstrap', type=float, default=0.0)
    p.add_argument('--sign', type=int, choices=(-1, 0, 1), default=1)
    p.add_argument('--fold', choices=('policy_validation', 'test'), default='policy_validation')
    p.add_argument('--seed', type=int, default=20261119)
    native = sys.argv[1:2] in (['collect'], ['evaluate'])
    if native:
        from isaaclab.app import AppLauncher

        AppLauncher.add_app_launcher_args(p)
    else:
        p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if a.absolute_policy and a.mode != 'propose':
        p.error('An absolute candidate is declared at propose time and carried in its checkpoint')
    if a.absolute_parent and (a.mode != 'evaluate' or a.sign != 0 or a.candidate or a.reference_control):
        p.error('The absolute parent is a standalone baseline with --sign 0')
    if a.reference_control and (a.mode != 'evaluate' or not a.teacher or a.sign != 0 or a.candidate):
        p.error('A reference control evaluates a frozen --teacher with --sign 0')
    if a.mode == 'collect' and not a.teacher:
        p.error('collect requires --teacher')
    if a.mode in ('fit', 'propose', 'audit-data') and not a.data:
        p.error('fitting requires --data')
    if a.mode == 'propose' and not a.model:
        p.error('propose requires --model')
    if a.bootstrap < 0 or a.horizon < 1 or a.width < 1:
        p.error('Invalid dynamics or actor settings')
    a.output.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(a) if native else None
    status = 0
    try:
        from ar5.tasks.side_move.joint.supermimic import contact_experiment

        settings = json.loads(a.config.read_text())
        if a.arm_step is not None:
            settings['arm_step_rad'] = a.arm_step
        if a.hand_step is not None:
            settings['hand_step_rad'] = a.hand_step
        getattr(contact_experiment, a.mode.replace('-', '_'))(a, settings)
    except BaseException:
        traceback.print_exc()
        (a.output / (a.mode + '-error.txt')).write_text(traceback.format_exc())
        status = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        if app is not None:
            os._exit(status)
    sys.exit(status)


if __name__ == '__main__':
    main()
