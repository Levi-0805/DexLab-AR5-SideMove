"""Build, validate, train and evaluate the four-stage SideMove LHTB bundle."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('probe-chain','probe-check','build-banks','check','train','evaluate'))
    preset = p.add_mutually_exclusive_group(required=True)
    preset.add_argument('--config', type=Path)
    preset.add_argument('--task', choices=['ppo-ultra'], help='Use the published SideMove Joint Training PPO Ultra recipe')
    p.add_argument('--push-starts', type=Path, help='Override the physical Push curriculum bank')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--num-envs',type=int)
    p.add_argument('--updates',type=int)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--fork-from',type=Path,help='New side-hold experiment: retain Stage1-3, initialize Stage4 anew.')
    p.add_argument('--robot-profile',choices=('legacy','dexgym-lab'))
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args()
    if a.fork_from and (a.checkpoint or a.mode!='train'):p.error('--fork-from is for a new training run, without --checkpoint')
    a.output.mkdir(parents=True,exist_ok=True)
    config_path = a.config if a.config else ROOT/'configs/SideMoveJointPPOUltra.json'
    cfg = json.loads(config_path.read_text())
    os.environ['AR5_ROBOT_PROFILE'] = a.robot_profile or cfg.get('robot_profile','legacy')
    if a.push_starts is None and cfg.get('push_starts_path'):
        a.push_starts = ROOT/cfg['push_starts_path']
    if os.environ['AR5_ROBOT_PROFILE']=='dexgym-lab' and a.mode in ('probe-chain','probe-check','build-banks'):
        p.error('Use prepare_lab_candidates.py and qualify_lab_bank.py for new-model reset banks')
    if a.mode == 'train':
        import fcntl
        lock = (a.output/'.learner.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('A learner is already using this output directory')
        if (a.output/'manifest.json').exists() and not a.checkpoint:
            p.error('Choose a fresh --output or supply --checkpoint to resume')
        if a.fork_from and (cfg.get('push_starts_path') or os.environ['AR5_ROBOT_PROFILE']=='dexgym-lab'):
            p.error('PPO Ultra starts with four random policies')
    app=AppLauncher(a);status=0
    try:
        if a.mode in ('probe-chain','probe-check','build-banks'):
            from ar5.tasks.side_move.joint.bootstrap import probe_chain,probe_check,build
            if a.mode=='probe-chain':probe_chain(cfg,a.output,a.num_envs or 256,a.device,cfg['seed'])
            elif a.mode=='probe-check':probe_check(cfg,a.output,a.num_envs or 128,a.device,cfg['seed'])
            else:build(cfg,a.output,a.num_envs or 1024,8192,a.device,cfg['seed'])
        else:
            from ar5.tasks.side_move.joint.runner import run
            run(a,cfg)
    except BaseException:
        import traceback
        (a.output/'error.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2)+'\n')
        traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


if __name__=='__main__':main()
