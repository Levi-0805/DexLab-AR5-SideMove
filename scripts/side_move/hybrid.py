"""Train or evaluate a learned hybrid TSC over immutable SideMove BBCs."""
import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('baseline','check','train','evaluate'))
    p.add_argument('--config',type=Path,default=Path('configs/SideMoveHybrid.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--num-envs',type=int)
    p.add_argument('--control-steps',type=int)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--hard-switch',action='store_true')
    p.add_argument('--transition-seconds',type=float,default=.04)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(a.config.read_text());app=AppLauncher(a);status=0
    try:
        from ar5.tasks.side_move.hybrid.runner import run
        run(a,cfg)
    except BaseException:
        import traceback
        (a.output/'error.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2)+'\n')
        traceback.print_exc();status=1
    finally:
        sys.stdout.flush();sys.stderr.flush();os._exit(status)


if __name__=='__main__':main()
