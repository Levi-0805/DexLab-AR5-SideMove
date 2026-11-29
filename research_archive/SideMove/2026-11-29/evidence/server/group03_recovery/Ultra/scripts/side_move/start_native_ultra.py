"""Run the audited server-side native-Ultra startup, without touching other runs."""
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,required=True)
    p.add_argument('--channel-worker',type=Path)
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    launch=json.loads((root/'native_check_launch.json').read_text());env=launch['env'];python=launch['command'][0]
    kit=launch['command'][-1];state=root/'native_startup_status.json'
    def status(phase,**values):
        data=dict(phase=phase,time=time.strftime('%Y-%m-%d %H:%M:%S'),**values)
        temporary=state.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(state)
        print('NATIVE_STARTUP',json.dumps(data),flush=True)
    status('waiting_for_completed_input_replay')
    while 'NATIVE_BANKS_COMPLETE' not in (a.input_dir/'build.log').read_text():
        text=(a.input_dir/'build.log').read_text()
        if 'Traceback (most recent call last)' in text:raise RuntimeError('Input replay failed; no learner launched')
        time.sleep(10)
    status('auditing_input_files')
    subprocess.run([python,'scripts/side_move/audit_native_inputs.py',str(a.input_dir)],cwd=root,env=env,check=True)
    import hashlib,shutil
    backup=root/'outputs/input-publication-backup';backup.mkdir(parents=True,exist_ok=True)
    for stem in ('SideMoveJointSideHold-LabNative','SideMovePushUltra-LabNative'):
        for extension in ('.pt','.json'):
            source=a.input_dir/(stem+extension);destination=root/'assets/reset_banks'/source.name
            if destination.exists():shutil.copyfile(destination,backup/destination.name)
            temporary=destination.with_suffix(destination.suffix+'.tmp');shutil.copyfile(source,temporary);temporary.replace(destination)
    out=root/'outputs/native-verified-check';out.mkdir(parents=True,exist_ok=True)
    command=[python,'-u','scripts/side_move/joint.py','check','--headless','--device','cuda:0',
        '--config','configs/SideMoveJointPPOUltraLab.json','--num-envs','4096','--output',str(out),kit]
    status('checking_4096_envs',check_output=str(out))
    with (out/'check.log').open('w') as f:
        subprocess.run(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
    check=json.loads((out/'check.json').read_text());entry=json.loads((out/'lab-starts.json').read_text())
    assert check['finite'] and check['observation_dim']==165 and check['servo_hz']==200
    assert check['handoff_physics_unchanged'] and check['partial_reset_isolated']
    assert all(row['body_clear']/row['candidates']>=.99 for row in entry.values()),entry
    assert all(row['entry_gate']/row['candidates']>=.95 for row in entry.values()),entry
    run=root/'outputs/sidemove/ultra-native-pd'
    run.mkdir(parents=True,exist_ok=True)
    assert not (run/'manifest.json').exists(),'Fresh training requires a fresh output directory'
    args=[python,'-u','scripts/side_move/joint.py','train','--headless','--device','cuda:0',
        '--config','configs/SideMoveJointPPOUltraLab.json','--updates','1500','--output',str(run),kit]
    with (run/'train.log').open('w') as f:
        learner=subprocess.Popen(args,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    watcher_args=['/usr/bin/python3','-u','scripts/side_move/training_briefs.py','--run',str(run),'--interval','500','--final-update','1500','--watch']
    with (run/'brief-watcher.log').open('a') as f:
        watcher=subprocess.Popen(watcher_args,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    relay=None
    if a.channel_worker:
        with (run/'brief-relay.log').open('a') as f:
            relay=subprocess.Popen(['/usr/bin/python3','-u','scripts/side_move/relay_training_briefs.py','--run',str(run),
                '--channel-worker',str(a.channel_worker)],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(learner_pid=learner.pid,watcher_pid=watcher.pid,relay_pid=relay.pid if relay else None,
        command=args,output=str(run),gpu_uuid=env['CUDA_VISIBLE_DEVICES'],
        stopped_v2_pid_alive=Path('/proc/385506').exists(),preserved_v1_pid_alive=Path('/proc/310395').exists(),
        config=json.loads((root/'configs/SideMoveJointPPOUltraLab.json').read_text()),
        input_audit=json.loads((a.input_dir/'audit.json').read_text()))
    assert not receipt['stopped_v2_pid_alive']
    (root/'native_training_launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (run/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
    status('learner_launched',**receipt)
    while True:
        if learner.poll() is not None:raise RuntimeError(f'New learner exited: {learner.returncode}; inspect {run}/train.log')
        if (run/'status.json').exists():
            progress=json.loads((run/'status.json').read_text())
            if progress['iteration']>=2:
                status('training_verified',iteration=progress['iteration'],samples=progress['samples'],
                    update_seconds=progress['seconds'],learner_pid=learner.pid,output=str(run))
                return
        time.sleep(10)


if __name__=='__main__':
    try:main()
    except BaseException:
        root=Path(__file__).resolve().parents[2]
        (root/'native_startup_error.txt').write_text(traceback.format_exc())
        raise
