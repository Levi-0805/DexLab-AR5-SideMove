"""Record an unchanged residual policy in native physics, then render its trace.

Two clips are selected by seed ID before simulation, never by success.
Rendering replays measured states; it is not another physics evaluation.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--video',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=32)
AppLauncher.add_app_launcher_args(p)
a=p.parse_args();a.enable_cameras=True
app=AppLauncher(a)
try:
    import torch,numpy as np,imageio.v2 as iio
    from PIL import Image,ImageDraw,ImageFont
    from ar5.tasks.side_move.joint import runner
    from ar5.tasks.side_move.joint.state import capture,unpack
    from ar5.tasks.side_move.fourfinger_training import ResidualBundle
    from ar5.tasks.side_move.wholehand import WholeHandPreparedEnv as PreparedGraspEnv
    from ar5.tasks.side_move.hand_synergy import finger_support,support_quality
    from ar5.tasks.side_move.stage1_probe.scene import contact_points
    torch.set_num_threads(4);torch.manual_seed(2026113003)
    a.output.mkdir(parents=True,exist_ok=True);a.video.parent.mkdir(parents=True,exist_ok=True)
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    for name,digest in saved['manifest']['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('Training source changed',name)
    cfg=dict(saved['manifest']['config'],lab_root='.migration-cache/dexgym-lab')
    payload,_=runner.load_banks(ROOT/cfg['bank_path'])
    native,_,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
    assert native.base.lab.fingerprints()==saved['manifest']['model_sha256']
    seeds=torch.load(ROOT/'artifacts/wholehand_20261201/seeds.pt',weights_only=False,map_location='cpu')
    env=PreparedGraspEnv(native,seeds);b=env.base
    model=ResidualBundle(env.observation_dim,a.device);model.load_state_dict(saved['model']);model.eval()
    env.reset(seed=2026113004,fixed_stage=2)
    seed_ids=env.seed_id.cpu().clone()
    selected=[int((seed_ids==k).nonzero()[0]) for k in range(2)]
    ids=torch.arange(a.num_envs,device=a.device)
    alive=torch.ones(a.num_envs,dtype=torch.bool,device=a.device)
    lifts=torch.zeros_like(alive);wins=lifts.clone();fails=lifts.clone();end=torch.full_like(ids,799)
    initial_z=env.start_z.clone();frames=[];speeds=[]
    with torch.no_grad():
        for step in range(800):
            old=env.stage.clone()
            action=model.act(env.observation(),env.noise_factor(),deterministic=True)[0]
            _,_,_,info=env.step(action,autoreset=False)
            lifts |= alive&info['success']&(old==2)
            won=alive&info['success']&(old==3);wins|=won
            finished=alive&(info['failed']|info['timeout']|won)
            fails |= alive&(info['failed']|info['timeout'])&~won
            end[finished]=step
            s=native.state();points,force=contact_points(b.scene['box_contact'],a.num_envs,b.physics_dt)
            loads=finger_support(points,force,b.box.data.root_pos_w,s['R'])
            quality=support_quality(loads,s['weight'])
            speeds.append(s['speed'][alive].cpu())
            if step%2==0 or finished.any():
                frames.append(dict(step=step,state=capture(b,ids),stage=old.cpu(),loads=loads.cpu(),
                    count=quality['count'].cpu(),qualified=quality['qualified'].cpu(),speed=s['speed'].cpu(),
                    gain=(s['pos'][:,2]-initial_z).cpu(),clearance=s['clearance'].cpu(),weight=s['weight'].cpu(),
                    alive=alive.cpu().clone()))
            alive &= ~finished
            if step%100==0:print('PHYSICS',step,'lift',int(lifts.sum()),'hold',int(wins.sum()),'active',int(alive.sum()),flush=True)
            if not alive.any():break
    evaluation=dict(iteration=saved["iteration"],num_envs=a.num_envs,lift=int(lifts.sum()),lift_hold=int(wins.sum()),
        failed=int(fails.sum()),source_pose_count=1,seed_count=2,development_only=True,full_chain=False,
        speed_p95_m_s=float(torch.cat(speeds).quantile(.95)),object_write_attempts=env.attempted_writes,
        selection='First lane for each seed, chosen before execution; no success filtering',
        clips=[dict(lane=i,seed=int(seed_ids[i]),lift=bool(lifts[i]),lift_hold=bool(wins[i]),end_tick=int(end[i])) for i in selected])
    runner.atomic_json(a.output/'local-evaluation.json',evaluation)
    torch.save(dict(frames=frames,evaluation=evaluation),a.output/'recorded-physics.pt')
    print('LOCAL_EVALUATION',json.dumps(evaluation),flush=True)
    import omni.replicator.core as rep,omni.usd
    from pxr import UsdGeom,Gf
    stage=omni.usd.get_context().get_stage()
    for i in range(1,a.num_envs):UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
    origin=b.scene.env_origins[0].cpu().numpy();anns=[]
    views=[((1.45,-1.5,1.35),(.28,-.08,.65)),((1.02,.65,.70),(.33,.12,.76)),((1.02,-1.02,.70),(.33,-.47,.76))]
    for j,(eye,target) in enumerate(views):
        path=f'/World/FourFingerVideoCamera{j}';cam=UsdGeom.Camera.Define(stage,path)
        cam.CreateFocalLengthAttr(26. if j==0 else 38.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,20.))
        b.sim.set_camera_view(np.asarray(eye)+origin,np.asarray(target)+origin,path)
        product=rep.create.render_product(path,(640,400));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([product]);anns.append(ann)
    fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font=ImageFont.truetype(fontpath,22);small=ImageFont.truetype(fontpath,19);title=ImageFont.truetype(fontpath,26)
    writer=iio.get_writer(str(a.video),fps=25,codec='libx264',quality=8,ffmpeg_params=['-threads','1','-movflags','+faststart'])
    zero=torch.tensor([0],device=a.device);frame_count=0
    for clip,case in enumerate(selected):
        rows=[r for r in frames if r['step']<=int(end[case]) and r['step']%2==0]
        last_image=None
        for row in rows:
            fields=unpack(row['state'][case:case+1].to(a.device))
            b.robot.write_joint_state_to_sim(fields['q'],fields['qd'],env_ids=zero)
            box=fields['box'].clone();box[:,:3]+=b.scene.env_origins[zero]
            table=fields['table'].clone();table[:,:3]+=b.scene.env_origins[zero]
            b.box.write_root_state_to_sim(box,env_ids=zero);b.table.write_root_pose_to_sim(table,env_ids=zero)
            b.sim.forward();b.scene.update(b.physics_dt)
            before=b.box.root_physx_view.get_transforms().clone()
            for _ in range(2):b.sim.render()
            assert torch.equal(before,b.box.root_physx_view.get_transforms()),'Rendering advanced physics'
            image=Image.new('RGB',(1920,720),'#10202a');draw=ImageDraw.Draw(image)
            phase='慢速抬升' if row['stage'][case]==2 else '全手保持'
            draw.text((18,9),f'1号卡 · 全手稳定抬升 · 第{saved["iteration"]}轮 | 种子 {int(seed_ids[case])+1}/2 | {phase} | t={(row["step"]+1)/50:.2f}s',font=title,fill='white')
            for j,ann in enumerate(anns):
                rgb=np.asarray(ann.get_data())[...,:3];image.paste(Image.fromarray(rgb),(640*j,54))
                draw.rectangle((640*j+8,63,640*j+210,94),fill='#10202a')
                draw.text((640*j+16,64),['整体动作','左手四指特写','右手四指特写'][j],font=small,fill='white')
            draw.text((18,478),f'实际新增抬升：{float(row["gain"][case])*100:.1f} cm',font=font,fill='white')
            draw.text((18,515),f'箱子实际速度：{float(row["speed"][case])*100:.1f} cm/s',font=font,fill='white')
            draw.text((18,552),'双手四指承托 + 自然拇指侧向支撑',font=font,fill='#a6dce3')
            for hand in range(2):
                x0=640*(hand+1)+22;load=row['loads'][case,hand];weight=float(row['weight'][case]);ok=bool(row['qualified'][case,hand])
                draw.text((x0,473),('左手' if hand==0 else '右手')+f'：{int(row["count"][case,hand])}/4 指承重  '+('本帧合格' if ok else '本帧未全合格'),font=font,fill='#63e1aa' if ok else '#ffbd73')
                for finger,label in enumerate(['食指','中指','无名指','小指']):
                    x=x0+finger*145;v=float(load[finger]);draw.text((x,513),label,font=small,fill='white')
                    draw.rectangle((x,549,x+118,568),fill='#30434c');draw.rectangle((x,549,x+118*min(v/(weight*.35),1),568),fill='#60c8ce' if v>weight*.01 else '#de8867')
                    draw.text((x,577),f'{v:.2f} N',font=small,fill='white')
            draw.text((18,633),'确定性策略物理轨迹回放 · 原速 1× · 预备抓取起点 · 局部抬升保持演示',font=font,fill='#ffcc83')
            draw.text((18,675),'两例按种子预先选定；柱状图仅显示四根长指承托力。视频不代表随机动作或完整流程成功率。',font=small,fill='#bbcbd1')
            writer.append_data(np.asarray(image));frame_count+=1;last_image=image
            if row['step'] in [0,100,200,300]:image.save(a.output/f'clip{clip+1}-step{row["step"]}.png')
            if frame_count%50==0:print('RENDER',frame_count,flush=True)
        if last_image:
            draw=ImageDraw.Draw(last_image);draw.rectangle((0,0,1920,53),fill='#10202a')
            draw.text((18,9),f'种子 {int(seed_ids[case])+1} 结果：'+('追加抬升并完成全手保持' if wins[case] else '本次未完成，请结合评估记录查看'),font=title,fill='#63e1aa' if wins[case] else '#ffbd73')
            for _ in range(25):writer.append_data(np.asarray(last_image));frame_count+=1
    writer.close()
    receipt=dict(checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),evaluation=evaluation,
        video=str(a.video),frames=frame_count,fps=25,render_mode='Native policy physics recorded locally, then exact measured state replay for camera rendering',server_training_modified=False)
    runner.atomic_json(a.output/'video-receipt.json',receipt);runner.atomic_json(a.video.with_suffix('.json'),receipt)
    print('VIDEO_COMPLETE',a.video,flush=True)
except BaseException:
    import traceback
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
