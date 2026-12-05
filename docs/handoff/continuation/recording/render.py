from pathlib import Path
import os,sys,json,hashlib
R=Path('/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/Ultra');O=Path('/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/recording');sys.path.insert(0,str(R))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,enable_cameras=True,device='cuda:0',kit_args='--/renderer/multiGpu/enabled=false'))
try:
 import torch,numpy as np,imageio.v2 as iio
 from ar5.tasks.side_move.joint import runner
 import omni.replicator.core as rep,omni.usd
 from pxr import UsdGeom,Gf
 from PIL import Image,ImageDraw,ImageFont
 torch.set_num_threads(4)
 saved=torch.load(O/'model.pt',map_location='cpu',weights_only=False);cfg=dict(saved['manifest']['config']);cfg['lab_root']='.migration-cache/dexgym-lab'
 payload,_=runner.load_banks(R/cfg['bank_path']);env,_,_=runner.setup_environment(cfg,payload,1,'cuda:0');b=env.base
 traces={k:torch.load(O/f'traces-{k}.pt',map_location='cpu',weights_only=False)for k in [5,6]};cases=[]
 # Show successes spanning all four XY quadrants; selection is explicit.
 for sx,sy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
  t=traces[5];candidates=[i for i,m in enumerate(t['metadata'])if t['wins'][i]and m['offset'][0]*sx>0 and m['offset'][1]*sy>0]
  if candidates:cases.append((5,max(candidates,key=lambda i:sum(abs(x)for x in t['metadata'][i]['offset'][:2]))))
 t=traces[6];successes=[i for i in range(len(t['metadata']))if t['wins'][i]]
 for axis in [0,1]:
  available=[i for i in successes if (6,i)not in cases]
  if available:cases.append((6,max(available,key=lambda i:abs(t['metadata'][i]['offset'][axis]))))
 failures=[i for i in range(len(t['metadata']))if not t['wins'][i]]
 if failures:cases.append((6,max(failures,key=lambda i:int(t['end'][i]))))
 stage=omni.usd.get_context().get_stage();origin=b.scene.env_origins[0].cpu().numpy()
 path='/World/RangeVideoCamera';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(24.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,20.));b.sim.set_camera_view(np.array((1.,1.5,1.2))+origin,np.array((.3,.1,.65))+origin,path)
 product=rep.create.render_product(path,(960,640));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([product])
 fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font=ImageFont.truetype(fontpath,23);small=ImageFont.truetype(fontpath,18);big=ImageFont.truetype(fontpath,35)
 dest=Path('/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/recording/sidemove-v4-u8300.mp4');writer=iio.get_writer(str(dest),fps=20,codec='libx264',quality=8,ffmpeg_params=['-threads','2','-movflags','+faststart']);count=0;zero=torch.tensor([0],device=env.device);receipts=[]
 def put(im):
  global count
  writer.append_data(np.asarray(im));count+=1
 def text(d,xy,s,color='white',f=None):d.text(xy,s,font=f or font,fill=color)
 def map_xy(d,xy=None):
  cx,cy,scale=1110,335,1450
  def point(x,y):return(cx+x*scale,cy-y*scale)
  d.rectangle((cx-.075*scale,cy-.075*scale,cx+.075*scale,cy+.075*scale),outline='#ffcc72',width=2)
  d.rectangle((cx-.05*scale,cy-.05*scale,cx+.05*scale,cy+.05*scale),outline='#70dcaf',width=3)
  d.rectangle((cx-.00855*scale,cy-.01275*scale,cx+.00855*scale,cy+.01275*scale),fill='#6675bc')
  d.line((cx-125,cy,cx+125,cy),fill='#596575');d.line((cx,cy-125,cx,cy+125),fill='#596575')
  text(d,(cx+115,cy+6),'X',f=small);text(d,(cx+6,cy-125),'Y',f=small)
  if xy is not None:
   px,py=point(*xy);d.ellipse((px-6,py-6,px+6,py+6),fill='#ff6677',outline='white',width=2)
 intro=Image.new('RGB',(1280,800),'#13202a');d=ImageDraw.Draw(intro)
 text(d,(55,55),'6号卡第四版 · 尚未合入全手改进',f=big)
 lines=['第8300轮策略 | 实际仿真轨迹回放 | 2倍速',
 '展示范围 A：X/Y各±5 cm，Z±2 cm，Yaw±10°',
 '探索范围 B：X/Y各±7.5 cm，Z±2 cm，Yaw±10°',
 '连续执行：待机接近 → 推送/接收 → 插入 → 抬升 → 保持',
 '选取不同方向成功样例；如有失败，也保留一个失败样例。',
 '样例视频不代表全部位置成功，也不代表真机验证。',
 'Z表示水平支撑面高度变化；桌面X/Y固定。']
 for j,line in enumerate(lines):text(d,(55,150+j*66),line,f=font)
 text(d,(55,690),'原第三版总跨度：X约1.71 cm / Y约2.55 cm / Z约0.4 cm',color='#abb7ca',f=small)
 for _ in range(100):put(intro)
 for case_number,(level,case)in enumerate(cases,1):
  t=traces[level];m=t['metadata'][case];offset=m['offset'];win=bool(t['wins'][case]);end=int(t['end'][case]);start_frame=count
  selected=[row for row in t['frames']if row['tick']<=end and row['tick']%5==0]
  label='完成全流程'if win else'未完成全流程';rate=t['report']['success_rate'];color='#70dcaf'if win else'#ff9a91'
  for j,row in enumerate(selected):
   s=row['state'][case:case+1].to(env.device);b.robot.write_joint_state_to_sim(s[:,:46],s[:,46:92],env_ids=zero)
   box=s[:,118:131].clone();box[:,:3]+=b.scene.env_origins[zero];table=s[:,131:138].clone();table[:,:3]+=b.scene.env_origins[zero]
   b.box.write_root_state_to_sim(box,env_ids=zero);b.table.write_root_pose_to_sim(table,env_ids=zero);b.sim.forward();b.scene.update(b.physics_dt)
   before=b.box.root_physx_view.get_transforms().clone()
   for _ in range(10 if j==0 else 3):b.sim.render()
   assert torch.equal(before,b.box.root_physx_view.get_transforms())
   im=Image.new('RGB',(1280,800),'#13202a');im.paste(Image.fromarray(np.asarray(ann.get_data())[...,:3]),(0,96));d=ImageDraw.Draw(im)
   phase=int(row['stage'][case]);name='待机接近'if phase<0 else['推送 / 接收','插入','抬升','保持'][phase]
   text(d,(18,10),f'第四版 · 第{saved["iteration"]}轮 · 案例 {case_number}/{len(cases)} · {label}',color=color)
   text(d,(18,48),f'初始偏移  X {offset[0]*100:+.2f} cm   Y {offset[1]*100:+.2f} cm   Z {offset[3]*100:+.2f} cm   Yaw {offset[2]:+.1f}°')
   text(d,(980,112),'箱子中心初始偏移',f=small);text(d,(980,150),'相对名义位置 / 俯视',f=small);map_xy(d,offset[:2])
   text(d,(980,485),'蓝色：第三版参考跨度',f=small);text(d,(980,520),'绿色：X/Y 各±5 cm',color='#70dcaf',f=small);text(d,(980,555),'黄色：X/Y 各±7.5 cm',color='#ffcc72',f=small)
   text(d,(980,605),f'本次本地整批：',f=small);text(d,(980,638),f'{t["report"]["successes"]}/{t["report"]["candidates"]} = {rate:.1%}',f=font)
   text(d,(18,750),f'{name}  |  仿真时间 {row["tick"]*.02:.1f} s  |  2倍速  |  策略执行轨迹回放',f=font)
   if j==0:
    for _ in range(30):put(im)
    im.save(O/f'preview-{case_number}.png')
   put(im)
   if count%100==0:print('VIDEO_FRAMES',count,flush=True)
  for _ in range(30):put(im)
  receipts.append(dict(level=level,case=case,metadata=m,success=win,end_tick=end,start_frame=start_frame,end_frame=count))
 summary=Image.new('RGB',(1280,800),'#13202a');sd=ImageDraw.Draw(summary)
 text(sd,(35,18),'同一策略 · 四个方向的成功起点对比',f=big)
 for index,(level,case)in enumerate(cases[:4],1):
  preview=Image.open(O/f'preview-{index}.png').crop((0,96,960,736)).resize((600,300))
  x=30+((index-1)%2)*640;y=85+((index-1)//2)*350;summary.paste(preview,(x,y))
  offset=traces[level]['metadata'][case]['offset'];text(sd,(x,y+305),f'X {offset[0]*100:+.2f} / Y {offset[1]*100:+.2f} / Z {offset[3]*100:+.2f} cm',f=small)
 text(sd,(35,765),'实际物理轨迹中的初始画面；成功样例精选，完整开发评估结果见配套JSON。',f=small)
 summary.save(O/'contactsheet.png')
 for _ in range(100):put(summary)
 writer.close();receipt=dict(iteration=saved['iteration'],model_sha256=hashlib.sha256((O/'model.pt').read_bytes()).hexdigest(),video=str(dest),fps=20,playback_speed=2,frames=count,clips=receipts,evaluation={str(k):v['report']for k,v in traces.items()},selection='Four successful level5 XY quadrants, two farthest successful level6 axis examples, one level6 failure if present',rendering='Recorded autonomous physical trajectory; replay writes are visualization only; original evaluations guard object writes',server_training_unchanged=True)
 dest.with_suffix('.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2));(O/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2));print('VIDEO_DONE',dest,count,flush=True)
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
