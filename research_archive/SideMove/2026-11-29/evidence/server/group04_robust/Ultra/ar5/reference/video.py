"""Annotated rendering of an audited physical reference, including slow replay."""
class Video:
    def __init__(self,u,out,view,labels):
        import numpy as np
        import imageio.v2 as iio
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom,Gf
        from PIL import ImageFont
        self.u,self.out,self.view,self.labels,self.np=u,out,view,labels,np;self.anns=[];self.keys={};self.frames=[]
        stage=omni.usd.get_context().get_stage();origin=u.scene.env_origins[view].cpu().numpy()
        for i in range(u.num_envs):
            if i!=view:UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
        for i,(eye,target) in enumerate([((1.50,-1.60,1.40),(.30,.03,.65)),((1.00,.75,.45),(.30,.00,.65))]):
            path=f'/World/SidePivot/Camera{i}';cam=UsdGeom.Camera.Define(stage,path);cam.CreateFocalLengthAttr(22.);cam.CreateClippingRangeAttr(Gf.Vec2f(.005,20.));u.sim.set_camera_view(np.array(eye)+origin,np.array(target)+origin,path)
            product=rep.create.render_product(path,(768,432));ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu');ann.attach([product]);self.anns.append(ann)
        self.font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23);self.writer=iio.get_writer(str(out/'side_pivot_reference.mp4'),fps=50/3,codec='libx264',quality=7,macro_block_size=16,ffmpeg_params=['-threads','1','-movflags','+faststart'])
        for _ in range(8):u.sim.render()
    def add(self,row):
        from PIL import Image,ImageDraw
        i=self.view;p=row['phase'][i];before=self.u.scene['object_0'].root_physx_view.get_transforms().clone()
        for _ in range(2):self.u.sim.render()
        assert before.equal(self.u.scene['object_0'].root_physx_view.get_transforms())
        im=Image.new('RGB',(1536,704),'#101820');d=ImageDraw.Draw(im)
        d.text((15,5),f'AR5/B06 侧推—重力倾转—双手托底：规则参考（无训练） | t={row["t"]:.2f}s | {self.labels[p]}',font=self.font,fill='white')
        for j,ann in enumerate(self.anns):im.paste(Image.fromarray(self.np.asarray(ann.get_data())[...,:3]),(j*768,48))
        lines=[f'重心到平台右边缘 Y：{row["com_edge"][i]*1000:+.1f} mm（负值=越过）；左侧缝隙 {row["left_gap"][i]*1000:.1f} mm；倾角 {row["tilt"][i]*180/self.np.pi:.1f}°',f'四指底部承力 右/左 {row["bottom_load"][i][0]:.2f}/{row["bottom_load"][i][1]:.2f} N（{row["finger_count"][i][0]}/{row["finger_count"][i][1]}指）；平台承力 {row["platform_load"][i]:.2f} N',f'掌面侧壁力 右/左 {row["palm_load"][i][0]:.2f}/{row["palm_load"][i][1]:.2f} N；承力中心 X {row["support_x"][i][0]*1000:.1f}/{row["support_x"][i][1]*1000:.1f} mm（空载无效）',f'整箱离台 {row["clearance"][i]*1000:.1f} mm；holding {row["holding"][i]/50:.2f}s；双臂底座固定，平台宽度=箱长=64cm',('原生物理仿真记录回放：箱体由重力与真实接触运动，无搬动物体、外力或焊接辅助。' if row.get('recording_replay') else '箱体完全由重力与真实碰撞响应运动；仅向机械臂/手部下发受限关节目标。')]
        for j,line in enumerate(lines):d.text((15,490+39*j),line,font=self.font,fill='#d8e6ef')
        self.writer.append_data(self.np.asarray(im));self.keys[p]=im.copy()
        if p in [4,5,6,7] and len(self.frames)<180:self.frames.append((im.copy(),row['t'],p))
    def close(self):
        for p,im in self.keys.items():im.save(self.out/f'phase_{p:02d}.png')
        if self.frames:
            from PIL import ImageDraw
            for im,tm,ph in self.frames:
                d=ImageDraw.Draw(im);d.rectangle((0,0,1536,44),fill='#101820');d.text((15,5),f'关键片段·4倍慢放 | 原始时间 t={tm:.2f}s | {self.labels[ph]}',font=self.font,fill='#ffd27d')
                for _ in range(4):self.writer.append_data(self.np.asarray(im))
        self.writer.close()
