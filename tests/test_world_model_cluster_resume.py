import importlib.util
from pathlib import Path


def test_interrupted_segment_launch_uses_its_latest_checkpoint_in_new_unit():
    path=Path(__file__).resolve().parents[1]/'scripts/side_move/run_world_model_cluster.py'
    spec=importlib.util.spec_from_file_location('wm_cluster',path);helper=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    class Nodes:
        commands=[]
        def active(self,*unused):return False
        def read_json(self,node,path):
            if path.name=='segment-exit.json':return dict(successful=False)
            if path.name=='exit.json':return dict(iteration=450,elapsed=2700)
        def command(self,node,command,check=True):self.commands.append(command);return 0,'not-found\n'
        def source(self,node):return Path('/code')
        def python_env(self,node):return Path('/python')
    node=Nodes();job=dict(node='local',output='/run/phase-01/shared',unit='phase1-shared',
        config='/run/config.json',checkpoint='/old/U200.pt',target_elapsed=8000)
    helper.launch(node,job)
    command=node.commands[-1]
    assert command[0]=='systemd-run' and job['unit'].startswith('phase1-shared-resume-')
    assert command[command.index('--checkpoint')+1]=='/run/phase-01/shared/latest.pt'
