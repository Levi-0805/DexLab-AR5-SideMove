"""Render a recorded AR5 native-physics trace; this is replay, not a new rollout."""
import argparse,json,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def main():
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('report',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--env',type=int,default=0);p.add_argument('--stride',type=int,default=3);a=p.parse_args();sys.argv=sys.argv[:1];rows=json.loads(a.trace.read_text());report=json.loads(a.report.read_text());a.output.mkdir(parents=True,exist_ok=False)
 from isaaclab.app import AppLauncher
 app=AppLauncher(dict(headless=True,enable_cameras=True,fast_shutdown=True,device='cuda:0',multi_gpu=False,kit_args='--/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false'))
 try:
  import torch
  from ar5.reference.scene import build
  from ar5.reference.video import Video
  from side_pivot_reference import LABELS
  u=build([report['parameters'][a.env]])
  def arr(x):return torch.tensor(x,device=u.device,dtype=torch.float32)
  u.scene['table'].write_root_pose_to_sim(arr([report['platform_center'][a.env]+[1,0,0,0]]));u.scene['table'].write_root_velocity_to_sim(torch.zeros(1,6,device=u.device));v=Video(u,a.output,0,LABELS)
  names=rows[0]['joint_names']['right'];robot=u.scene['robot'];index=[names.index(n) for n in robot.joint_names]
  for k,row in enumerate(rows):
   if k%a.stride:continue
   q=arr([[row['joints']['right'][a.env][i] for i in index]]);robot.write_joint_state_to_sim(q,torch.zeros_like(q));u.scene['object_0'].write_root_pose_to_sim(arr([row['box'][a.env]+row['quaternion'][a.env]]));u.scene['object_0'].write_root_velocity_to_sim(torch.zeros(1,6,device=u.device));u.sim.forward();u.scene.update(u.physics_dt)
   selected={key:({s:[z[a.env]] for s,z in value.items()} if isinstance(value,dict) and key!='joint_names' else [value[a.env]] if isinstance(value,list) and len(value)==len(report['parameters']) else value) for key,value in row.items()};selected['recording_replay']=True;v.add(selected)
   if k%150==0:(a.output/'render_progress.json').write_text(json.dumps(dict(frame=k,total=len(rows),recording_t=row['t'])))
  v.close();(a.output/'render_receipt.json').write_text(json.dumps(dict(robot='AR5/B06',physics_trace=str(a.trace),render_only=True,no_new_dynamics_claim=True,frames=len(rows[::a.stride]),fps=50/a.stride,views=2),indent=2)+'\n');sys.stdout.flush();os._exit(0)
 except BaseException as error:
  import traceback
  (a.output/'error.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc()),indent=2)+'\n');sys.stderr.flush();os._exit(1)
if __name__=='__main__':main()
