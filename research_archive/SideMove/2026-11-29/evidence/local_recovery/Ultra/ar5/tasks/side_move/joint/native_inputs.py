"""Native input-generation mechanics; no policy weights or object assistance."""
import xml.etree.ElementTree as ET
import torch
from ar5.lab_control import BareArmGravity
from .state import unpack,pack,capture
from .holding import gates as holding_gates
from ..stage2_probe.logic import initial_gate as open_gate
from ..lift_probe.logic import initial_gate as lift_gate
from ..stage1_probe.logic import progress_pose


class NativeInputGenerator:
    def __init__(self,env,controls=15,left_inward=.020,right_inward=.005):
        self.env=env;self.base=b=env.base;self.controls=controls
        self.left_inward,self.right_inward=left_inward,right_inward
        model=ET.parse(b.lab.urdf).getroot();joints={j.get('name'):j for j in model.findall('joint')}
        self.gravity=BareArmGravity(model,joints,device=env.device,dtype=torch.float32)
        self.ids=torch.arange(env.num_envs,device=env.device)

    def proposal(self,rows,stage,jitter=False):
        b=self.base;n=len(rows);f=unpack(rows.to(self.env.device).clone())
        valid=torch.ones(n,dtype=torch.bool,device=self.env.device)
        # New draws expand a source pose's physical neighbourhood; original
        # training and held-out source pools are never mixed.
        if jitter:
            draw=torch.rand_like(f['dr'])
            low=f['dr'].new_tensor([.85,.28,.90,.90,.30,.25])
            width=f['dr'].new_tensor([.30,.14,.20,.20,.10,.10])
            f['dr']=low+draw*width
            # Joint-position proposals remain close to the same contact grasp.
            for offset in (7,20):
                f['target'][:,offset:offset+6]+=(torch.rand(n,6,device=self.env.device)-.5)*.010
        if stage==3:
            f['box'][:,2]+=.05;f['box'][:,7:]=0;f['qd'].zero_()
            for side,kin in enumerate(b.arms):
                for field,columns in (('q',b.arm_ids[side*7:(side+1)*7]),
                                      ('target',b.arm_columns[side*7:(side+1)*7])):
                    q=f[field][:,columns];T,_=kin.fk_jac(q);position=T[:,:3,3].clone()
                    position[:,2]+=.05
                    position[:,1]+=-self.left_inward if side==0 else self.right_inward
                    solved,error=kin.solve(q,position,T[:,:3,:3],iterations=50)
                    actual,_=kin.fk_jac(solved)
                    valid &= (error<.002)&((actual[:,:3,:3]-T[:,:3,:3]).square().sum((1,2)).sqrt()<.04)
                    f[field][:,columns]=solved
        f['target'].clamp_(b.limits[:,0],b.limits[:,1])
        return pack(f).cpu(),valid

    def initialize(self,rows,stage,jitter=False):
        b=self.base;n=len(rows);ids=self.ids[:n]
        proposal,valid=self.proposal(rows,stage,jitter)
        self.env.restore(proposal,ids,torch.full_like(ids,stage))
        qhand=b.robot.data.joint_pos[ids][:,b.hand_ids]
        columns=torch.tensor(b.hand_columns,device=self.env.device)
        # Retain old contact preloads with old/new hand Kp = 1.5/6.
        target=b.targets[ids[:,None],columns]
        b.targets[ids[:,None],columns]=qhand+.25*(target-qhand)
        q=b.robot.data.joint_pos[:,b.arm_ids]
        contact_error=b.targets[:,b.arm_columns]-q
        load=b.robot.root_physx_view.get_gravity_compensation_forces()[:,b.arm_ids]-self.gravity(q)
        if stage>=2:
            for side,kin in enumerate(b.arms):
                sl=slice(side*7,(side+1)*7);T,J=kin.fk_jac(q[:,sl])
                point=b.box.data.root_pos_w-b.scene.env_origins;point=point.clone()
                point[:,1]+=.32 if side==0 else -.32;point[:,2]-=.0625
                force=torch.zeros_like(point);force[:,2]=b.mass*9.81*(.5 if stage==3 else .15)
                force[:,1]=(-1 if side==0 else 1)*2.
                moment=torch.linalg.cross(point-T[:,:3,3],force)
                load[:,sl]+=(J.transpose(1,2)@torch.cat((force,moment),-1)[:,:,None]).squeeze(-1)
        old_gain=q.new_tensor([600.]*4+[120.]*3).repeat(2)
        # Preserve historical contact command error as an initial proposal.
        # It is not a runtime force controller or a claim of new-policy success.
        contact_bias=contact_error*old_gain/b.servo.kp if stage<=1 else torch.zeros_like(q)
        reference=(q+contact_bias+load/b.servo.kp).clamp(q-.12,q+.12).clamp(b.servo.low,b.servo.high)
        columns=torch.tensor(b.arm_columns,device=self.env.device)
        b.targets[ids[:,None],columns]=reference[ids]
        b.servo.reference[ids]=reference[ids]
        return valid

    def gate(self,s,stage,family=None):
        safe=(s['body_force']<2)&(s['arm_table_force']<2)&(s['hand_table_force'].sum(-1)<3)
        safe &= (s['speed']<.15)&(s['spin']<1.)&(s['tilt']<.4)
        if family is not None:
            progress=progress_pose(s)[0]
            phase=(s['left_push']>.4 if family==0 else progress>=.55 if family==1 else
                   (s['bottom_load'][:,1]>.10*s['weight'])&(progress>=.75))
            return safe&phase
        if stage==0:return safe&(s['platform_load']>.5*s['weight'])
        if stage==1:return open_gate(s)
        if stage==2:return lift_gate(s,3)
        hard,soft=holding_gates(s)
        return hard&soft

    @torch.no_grad()
    def settle(self,rows,stage,jitter=False,family=None):
        from .bootstrap import guards,unguard
        n=len(rows);valid=self.initialize(rows,stage,jitter);original,attempts=guards(self.env)
        try:
            for t in range(self.controls):
                self.base.physics();s=self.env.state()
                if t>=self.controls-3:valid &= self.gate(s,stage,family)[:n]
        finally:unguard(self.env,original)
        assert not attempts,'Qualification attempted an object-state write'
        result=capture(self.base,self.ids[:n])
        self.last_state=s
        valid &= torch.isfinite(result.to(valid.device)).all(-1)
        return result,valid.cpu()

    @torch.no_grad()
    def replay(self,rows,stage,family=None):
        """Recheck captured states from reset, without applying preload twice."""
        from .bootstrap import guards,unguard
        n=len(rows);ids=self.ids[:n]
        self.env.restore(rows,ids,torch.full_like(ids,stage))
        valid=torch.ones(n,dtype=torch.bool,device=self.env.device)
        original,attempts=guards(self.env)
        try:
            for t in range(self.controls):
                self.base.physics();s=self.env.state()
                if t>=self.controls-3:valid &= self.gate(s,stage,family)[:n]
        finally:unguard(self.env,original)
        assert not attempts
        self.last_state=s
        states=capture(self.base,ids)
        valid &= torch.isfinite(states.to(valid.device)).all(-1)
        return states,valid.cpu()
