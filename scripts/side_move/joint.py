"""Build, validate, train and evaluate the four-stage SideMove LHTB bundle."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('probe-chain','probe-check','build-banks','check','train','evaluate'))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--num-envs',type=int)
    p.add_argument('--updates',type=int)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--push-starts',type=Path,help='Qualified training-only Push/Receive snapshots')
    p.add_argument('--fork-from',type=Path,help='New side-hold experiment: retain Stage1-3, initialize Stage4 anew.')
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args()
    if a.fork_from and (a.checkpoint or a.mode!='train'):p.error('--fork-from is for a new training run, without --checkpoint')
    a.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(a.config.read_text());app=AppLauncher(a);status=0
    try:
        if a.mode in ('probe-chain','probe-check','build-banks'):
            from ar5.tasks.side_move.joint.bootstrap import probe_chain,probe_check,build
            if a.mode=='probe-chain':probe_chain(cfg,a.output,a.num_envs or 256,a.device,cfg['seed'])
            elif a.mode=='probe-check':probe_check(cfg,a.output,a.num_envs or 128,a.device,cfg['seed'])
            else:build(cfg,a.output,a.num_envs or 1024,8192,a.device,cfg['seed'])
        else:
            if cfg.get('algorithm')=='supermimic':
                if a.fork_from:p.error('SuperMimic starts fresh or resumes its own checkpoint; --fork-from is PPO-only')
                from ar5.tasks.side_move.joint.supermimic.runner import run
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
