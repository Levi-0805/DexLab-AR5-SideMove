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
 torch.set_num_threads(4);modelpath=R/'transfer/native-video-model.pt';candidate=torch.load(modelpath,map_location='cpu',weights_only=False);parent=torch.load(R/'Ultra/frozen/latest.pt',map_location='cpu',weights_only=False);cfg=parent['manifest']['config'];payload,_=runner.load_banks(R/'Ultra'/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,1,'cuda:0');b=env.base;out=R/f'reports/native-video-{candidate["iteration"]}';frames=torch.load(out/'recorded-physics.pt',map_location='cpu',weights_only=False);report=json.loads((out/'evaluation.json').read_text())
 tr=np.load(out/'diagnostics/trace.npz');wins=np.any(tr['alive']&tr['success']&~tr['failed']&(tr['stage']==3),axis=0);assert wins.sum()>=5 and (~wins).sum()>=3;selected=[int(x)for x in np.flatnonzero(wins)[:5]]+[int(x)for x in np.flatnonzero(~wins)[:3]]
 import omni.replicator.core as rep,omni.usd
 from pxr import UsdGeom,Gf
 from PIL import Image,ImageDraw,ImageFont
 stage=omni.usd.get_context().get_stage()
 for i in range(1,env.num_envs):UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
 origin=b.scene.env_origins[0].cpu().numpy();anns=[]
 for j,(eye,target) in enumerate([((1.,1.5,1.2),(.3,.1,.65))]):
  path=f'/World/NativeVideoCam{j}';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(24.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,20.));b.sim.set_camera_view(np.array(eye)+origin,np.array(target)+origin,path);prod=rep.create.render_product(path,(768,576));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([prod]);anns.append(ann)
 font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20);dest=Path('/home/aaa/桌面')/f'第三版_6号卡Ultra_第{candidate["iteration"]}轮_5成功3失败_案例合集.mp4';writer=iio.get_writer(str(dest),fps=50/3,codec='libx264',quality=8,ffmpeg_params=['-threads','1','-movflags','+faststart']);zero=torch.tensor([0],device=env.device);count=0;clips=[]
 for clip_index,case in enumerate(selected,1):
  end=int(np.flatnonzero(tr['alive'][:,case])[-1]);clips.append(dict(case=case,success=bool(wins[case]),end_tick=end,start_frame=count))
  card=Image.new('RGB',(768,688),'#13202a');cd=ImageDraw.Draw(card);cd.text((45,190),f'第三版 Ultra · 第{candidate["iteration"]}轮',font=font,fill='white');cd.text((45,250),f'案例 {clip_index}/8 · 原始样本 {case}',font=font,fill='white');cd.text((45,305),'完整任务成功'if wins[case]else'未完成完整任务',font=font,fill='#70dcaf'if wins[case]else'#f0a29a');cd.text((45,370),'原批次：61/64 成功；本视频选取 5 成功 + 3 失败',font=font,fill='white');cd.text((45,410),'实测物理轨迹回放 · 选例比例不代表总体成功率',font=font,fill='white')
  for _ in range(17):writer.append_data(np.asarray(card));count+=1
  for row in frames:
   if row['tick']>end:break
   state=row['state'][case:case+1].to(env.device);b.robot.write_joint_state_to_sim(state[:,:46],state[:,46:92],env_ids=zero);box=state[:,118:131].clone();box[:,:3]+=b.scene.env_origins[zero];table=state[:,131:138].clone();table[:,:3]+=b.scene.env_origins[zero];b.box.write_root_state_to_sim(box,env_ids=zero);b.table.write_root_pose_to_sim(table,env_ids=zero);b.sim.forward();b.scene.update(b.physics_dt)
   before=b.box.root_physx_view.get_transforms().clone()
   for _ in range(12 if row['tick']==0 else 3):b.sim.render()
   assert torch.equal(before,b.box.root_physx_view.get_transforms()),'Rendering changed physical transforms'
   im=Image.new('RGB',(768,688),'#13202a');draw=ImageDraw.Draw(im)
   for j,ann in enumerate(anns):im.paste(Image.fromarray(np.asarray(ann.get_data())[...,:3]),(j*768,72))
   ph=int(row['stage'][case]);result='完整任务成功'if wins[case]else'未完成样例';draw.text((12,7),f'第三版 · GPU6 Ultra · 第{candidate["iteration"]}轮 · 实测轨迹回放',font=font,fill='white');draw.text((12,38),f'案例 {clip_index}/8（样本{case}）：{result} | '+['Push','Insert','Lift','Hold'][ph]+f' | t={row["tick"]/50:.2f}s',font=font,fill='white');loads=row['bottom'][case];draw.text((12,658),f'底托 L/R {loads[0]:.2f}/{loads[1]:.2f} N | 离台 {row["clearance"][case]*1000:.1f}mm',font=font,fill='white');writer.append_data(np.asarray(im));count+=1
   if count%50==0:print('RENDER_FRAMES',count,flush=True)
 writer.close();receipt=dict(checkpoint_global=candidate['iteration'],recovery_update=candidate['recovery_update'],model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),local_physical_envs=64,render_envs=1,local_evaluation=report,clips=clips,frames=count,fps=50/3,video=str(dest),render_mode='Replay of locally evaluated policy physical states; no object aid during scored rollout, rendering not a new physical trial',server_training_unmodified=True);dest.with_suffix('.json').write_text(json.dumps(receipt,indent=2));(out/'video-5success-3failure-receipt.json').write_text(json.dumps(receipt,indent=2));print('VIDEO_COMPLETE',str(dest),flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
