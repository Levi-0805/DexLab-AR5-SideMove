"""Evaluate a copied GPU6 checkpoint locally, then render its recorded physics."""
from pathlib import Path
import os,sys,json,hashlib
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'Ultra'),str(R/'scripts')];os.environ['AR5_ROBOT_PROFILE']='dexgym-lab'
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,enable_cameras=True,device='cuda:0',kit_args='--/renderer/multiGpu/enabled=false'))
try:
 import torch,numpy as np,imageio.v2 as iio
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from ar5.tasks.side_move.joint.state import capture
 from predicate_monitor_detailed import evaluate
 torch.set_num_threads(4);modelpath=R/'transfer/native-video-model.pt';candidate=torch.load(modelpath,map_location='cpu',weights_only=False);parent=torch.load(R/'Ultra/frozen/latest.pt',map_location='cpu',weights_only=False);cfg=parent['manifest']['config'];payload,_=runner.load_banks(R/'Ultra'/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,64,'cuda:0');b=env.base;policy=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,271130).to(env.device);policy.load_state_dict(candidate['model']);out=R/f'reports/native-video-{candidate["iteration"]}';out.mkdir(exist_ok=True);frames=[];ticks=[0];ids=torch.arange(env.num_envs,device=env.device);advance=env.advance
 def record(action):
  stage=env.stage.clone();result=advance(action)
  if ticks[0]%3==0:
   s=result[-1]['state'];frames.append(dict(tick=ticks[0],state=capture(b,ids),stage=stage.cpu(),bottom=s['bottom_load'].cpu(),clearance=s['clearance'].cpu()))
  ticks[0]+=1;return result
 env.advance=record;report,_=evaluate(env,policy,payload,20461116,chain=True,output=out/'diagnostics');env.advance=advance;torch.save(frames,out/'recorded-physics.pt');(out/'evaluation.json').write_text(json.dumps(report,indent=2));print('VIDEO_LOCAL_EVAL',json.dumps({k:report[k]for k in ['candidates','successes','stage_completions','object_write_attempts']}),flush=True)
 tr=np.load(out/'diagnostics/trace.npz');wins=np.any(tr['alive']&tr['success']&~tr['failed']&(tr['stage']==3),axis=0);selected=[]
 if wins.any():selected.append(int(np.flatnonzero(wins)[0]))
 if (~wins).any():selected.append(int(np.flatnonzero(~wins)[0]))
 elif wins.sum()>1:selected.append(int(np.flatnonzero(wins)[1]))
 import omni.replicator.core as rep,omni.usd
 from pxr import UsdGeom,Gf
 from PIL import Image,ImageDraw,ImageFont
 stage=omni.usd.get_context().get_stage()
 for i in range(1,env.num_envs):UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
 origin=b.scene.env_origins[0].cpu().numpy();anns=[]
 for j,(eye,target) in enumerate([((1.3,-1.7,1.5),(.3,.1,.65)),((1.,1.5,1.2),(.3,.1,.65))]):
  path=f'/World/NativeVideoCam{j}';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(24.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,20.));b.sim.set_camera_view(np.array(eye)+origin,np.array(target)+origin,path);prod=rep.create.render_product(path,(768,576));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([prod]);anns.append(ann)
 font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22);dest=Path('/home/aaa/桌面')/f'第三版_6号卡Ultra_第{candidate["iteration"]}轮_仿真执行视频.mp4';writer=iio.get_writer(str(dest),fps=50/3,codec='libx264',quality=8,ffmpeg_params=['-threads','1','-movflags','+faststart']);zero=torch.tensor([0],device=env.device);count=0;clips=[]
 for case in selected:
  end=int(np.flatnonzero(tr['alive'][:,case])[-1]);clips.append(dict(case=case,success=bool(wins[case]),end_tick=end))
  for row in frames:
   if row['tick']>end:break
   state=row['state'][case:case+1].to(env.device);b.robot.write_joint_state_to_sim(state[:,:46],state[:,46:92],env_ids=zero);box=state[:,118:131].clone();box[:,:3]+=b.scene.env_origins[zero];table=state[:,131:138].clone();table[:,:3]+=b.scene.env_origins[zero];b.box.write_root_state_to_sim(box,env_ids=zero);b.table.write_root_pose_to_sim(table,env_ids=zero);b.sim.forward();b.scene.update(b.physics_dt)
   before=b.box.root_physx_view.get_transforms().clone()
   for _ in range(2):b.sim.render()
   assert torch.equal(before,b.box.root_physx_view.get_transforms()),'Rendering changed physical transforms'
   im=Image.new('RGB',(1536,672),'#13202a');draw=ImageDraw.Draw(im)
   for j,ann in enumerate(anns):im.paste(Image.fromarray(np.asarray(ann.get_data())[...,:3]),(j*768,48))
   ph=int(row['stage'][case]);result='完整任务成功'if wins[case]else'未完成样例';draw.text((12,9),f'第三版 · GPU6 Ultra · 第{candidate["iteration"]}轮 | 样例 {case}：{result} | '+['Push','Insert','Lift','Hold'][ph],font=font,fill='white');loads=row['bottom'][case];draw.text((12,634),f'实测物理轨迹回放 | t={row["tick"]/50:.2f}s | 底托 L/R {loads[0]:.2f}/{loads[1]:.2f} N | 离台 {row["clearance"][case]*1000:.1f}mm',font=font,fill='white');writer.append_data(np.asarray(im));count+=1
   if count%50==0:print('RENDER_FRAMES',count,flush=True)
 writer.close();receipt=dict(checkpoint_global=candidate['iteration'],recovery_update=candidate['recovery_update'],model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),local_physical_envs=64,local_evaluation=report,clips=clips,frames=count,fps=50/3,video=str(dest),render_mode='Replay of locally evaluated policy physical states; no object aid during scored rollout, rendering not a new physical trial',server_training_unmodified=True);dest.with_suffix('.json').write_text(json.dumps(receipt,indent=2));(out/'video-receipt.json').write_text(json.dumps(receipt,indent=2));print('VIDEO_COMPLETE',str(dest),flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
