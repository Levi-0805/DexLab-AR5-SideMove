import sys,os,json,argparse
from pathlib import Path
r=Path(__file__).resolve().parents[1];os.environ['AR5_ROBOT_PROFILE']='dexgym-lab';sys.path[:0]=[str(r/'torque'),str(r/'scripts')]
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,enable_cameras=True,device='cuda:0',kit_args='--/renderer/multiGpu/enabled=false'))
try:
 import torch,numpy as np,imageio.v2 as iio
 import omni.replicator.core as rep
 from pxr import UsdGeom,Gf
 import omni.usd
 from PIL import Image,ImageDraw,ImageFont
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.env import JointEnv
 from ar5.tasks.side_move.joint.bank import ResetBank
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor_detailed import evaluate
 torch.set_num_threads(4);parent=torch.load(r/'torque/frozen/latest.pt',map_location='cpu',weights_only=False);cfg=parent['manifest']['config'];payload,_=runner.load_banks(r/'torque'/cfg['bank_path']);env=JointEnv(1,'cuda:0',cfg['seed'],ResetBank(payload['seeds'],payload['groups']),holding_ready=payload.get('holding_ready'),stage_ready=payload.get('stage_ready'))
 candidate=r/'reports/bc-torque-v7-realchain-v4/initialized.pt';b=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,cfg['seed']).to(env.device);b.load_state_dict(torch.load(candidate,map_location='cpu',weights_only=False)['model'])
 tr=np.load(r/'reports/bc-torque-v7-realchain-eval-v4-readbackv2/chain-diagnostics/trace.npz');wins=np.any(tr['alive']&tr['success']&~tr['failed']&(tr['stage']==3),axis=0);selected=[int(np.flatnonzero(wins)[0]),int(np.flatnonzero(~wins)[0])];order=torch.randperm(64,generator=torch.Generator().manual_seed(20461116));out=Path('/home/aaa/桌面/5号卡_当前改进策略_成功与失败示例.mp4');writer=iio.get_writer(str(out),fps=50/3,codec='libx264',quality=7,ffmpeg_params=['-threads','1']);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',20)
 stage=omni.usd.get_context().get_stage();cams=[]
 for j,(eye,target) in enumerate([((1.3,-1.7,1.5),(.3,.1,.65)),((1.0,1.5,1.2),(.3,.1,.65))]):
  path=f'/World/ReviewCamera{j}';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(24.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,20.));env.base.sim.set_camera_view(eye,target,path);prod=rep.create.render_product(path,(640,480));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([prod]);cams.append(ann)
 for _ in range(8):env.base.sim.render()
 results=[];original=env.advance
 for case in selected:
  tick=[0];ix=order[case:case+1];pool=dict(payload,holdout=payload['holdout'][:,ix],holdout_groups=payload['holdout_groups'][:,ix])
  def advance(action):
   old=int(env.stage[0]);result=original(action)
   if tick[0]%3==0:
    env.base.sim.render();im=Image.new('RGB',(1280,560),'#13202a');draw=ImageDraw.Draw(im)
    for j,ann in enumerate(cams):im.paste(Image.fromarray(np.asarray(ann.get_data())[...,:3]),(j*640,40))
    s=result[-1]['state'];draw.text((10,5),f'本地 BC 策略自主执行 | 开发样本 {case} | {tick[0]/50:.2f}s | '+['Push','Insert','Lift','Hold'][old],font=font,fill='white');draw.text((10,525),f'底部承力 L/R {s["bottom_load"][0,0]:.2f}/{s["bottom_load"][0,1]:.2f} N | 离台 {s["clearance"][0]*1000:.1f}mm | 非服务器原 PPO',font=font,fill='white');writer.append_data(np.asarray(im))
   tick[0]+=1
   if tick[0]%100==0:print('VIDEO_PROGRESS',case,tick[0],flush=True)
   return result
  env.advance=advance;report,_=evaluate(env,b,pool,20461116,chain=True);results.append(dict(development_case=case,bank_index=int(ix[0]),result=report));env.advance=original
 writer.close();out.with_suffix('.json').write_text(json.dumps(dict(policy=str(candidate),selection='One previously successful and one failed development case, rerun in one physical environment; new outcomes recorded, not population estimate',results=results),indent=2));print('VIDEO_DONE',out,flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();os._exit(0)
