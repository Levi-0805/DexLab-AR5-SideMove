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
    preset.add_argument('--task', choices=['ppo-ultra', 'ppo-ultra-bptt', 'ppo-ultra-bptt-bounded', 'wm-bptt', 'wm-bptt-contact'], help='Select a SideMove Joint Training recipe')
    p.add_argument('--push-starts', type=Path, help='Override the physical Push curriculum bank')
    p.add_argument('--contact-data', type=Path, help='Persistent real contact archive for wm-bptt-contact')
    p.add_argument('--contact-model', type=Path, help='Optional fitted dynamics for a fresh contact learner')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--num-envs',type=int)
    p.add_argument('--updates',type=int)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--fork-from',type=Path,help='New side-hold experiment: retain Stage1-3, initialize Stage4 anew.')
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    a=p.parse_args()
    if a.fork_from and (a.checkpoint or a.mode!='train'):p.error('--fork-from is for a new training run, without --checkpoint')
    a.output.mkdir(parents=True,exist_ok=True)
    preset_name = 'SideMoveJointWMBPTT.json' if a.task in ('wm-bptt','wm-bptt-contact') else 'SideMoveJointPPOUltra.json'
    config_path = a.config if a.config else ROOT/'configs'/preset_name
    cfg = json.loads(config_path.read_text())
    if a.task == 'wm-bptt-contact':
        cfg['contact'] = json.loads((ROOT/'configs/SideMoveContactBPTT.json').read_text())
        cfg['contact_loss_weight'] = cfg['contact']['contact_loss_weight']
        cfg['wm_hidden'] = [cfg['contact']['joint_width']] * 3
        cfg['bootstrap_gradient_weight_by_stage'] = cfg['contact']['joint_bootstrap_gradient_weights']
    if cfg.get('contact') and a.mode in ('train','check') and not a.contact_data:
        p.error('Supply --contact-data produced by the contact_bptt collect command')
    if a.contact_model and (not cfg.get('contact') or a.checkpoint or a.mode not in ('train','check')):
        p.error('--contact-model initializes dynamics on a new contact run')
    if a.contact_data and not cfg.get('contact'):
        p.error('--contact-data requires the contact recipe')
    if a.task in ('ppo-ultra-bptt', 'ppo-ultra-bptt-bounded'):
        cfg['push_bptt'] = json.loads((ROOT/'configs/SideMovePushBPTT.json').read_text())
        if a.task == 'ppo-ultra-bptt-bounded':
            cfg['push_bptt'].update(acceptance='bounded_trial', increment_kl=.0005)
    if a.push_starts is None and cfg.get('push_starts_path'):
        a.push_starts = ROOT/cfg['push_starts_path']
    if cfg.get('push_starts_path') and a.mode == 'train':
        import fcntl
        lock = (a.output/'.learner.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('A learner is already using this output directory')
        if (a.output/'manifest.json').exists() and not a.checkpoint:
            p.error('Choose a fresh --output or supply --checkpoint to resume')
        if a.fork_from:
            p.error('This curriculum starts with four random policies')
    app=AppLauncher(a);status=0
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
