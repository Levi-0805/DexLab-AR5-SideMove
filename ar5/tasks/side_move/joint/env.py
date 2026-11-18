"""One native scene, four skill labels, and physical handoffs without resets."""
import json
import torch
from ar5 import ROOT
from ..stage1_probe.env import Stage1Env, READY
from ..stage1_probe.scene import contact_points
from ..stage1_probe import logic as s1
from ..stage2_probe import logic as s2
from ..lift_probe import logic as lift
from ..stage3_probe_v1_side import logic as s3
from .state import DWELL, SECONDS, capture, unpack
from . import holding
from .curriculum import restore_history


class JointEnv:
    observation_dim=165

    def __init__(self,num_envs=2048,device='cuda:0',seed=20261115,banks=None,holding_ready=None):
        self.base=Stage1Env(num_envs,device,seed,reward_version='v7')
        self.num_envs,self.device,self.seed=num_envs,device,seed
        b=self.base
        self.stage=torch.zeros(num_envs,dtype=torch.long,device=device)
        self.opened=torch.zeros(num_envs,dtype=torch.bool,device=device)
        self.initial_right_z=torch.zeros(num_envs,device=device)
        self.start_pos=torch.zeros(num_envs,3,device=device)
        self.goal_pos=torch.zeros_like(self.start_pos)
        self.start_yaw=torch.zeros(num_envs,device=device)
        self.chain_origin=torch.zeros(num_envs,dtype=torch.bool,device=device)
        self.bank_source=torch.full_like(self.stage,-1)
        self.bank_index=torch.zeros_like(self.stage)
        self.bank_group=torch.full_like(self.stage,-1)
        self.banks=banks
        self.push_starts=None
        self.compact_adapter=None
        self.holding_ready=holding_ready
        self.side_hold=holding_ready is not None
        self.hold_window=holding.HoldWindow(num_envs,device) if self.side_hold else None
        self.completed=[]
        self.chain_attempts=self.chain_successes=0
        self.dwell_required=torch.tensor(DWELL,device=device)
        self.max_steps=torch.tensor(SECONDS,device=device).mul(50).long()
        self._calibrate()
        self.enter(torch.arange(num_envs,device=device),self.stage)

    def _calibrate(self):
        b=self.base
        readies=[torch.tensor(READY,device=self.device)]
        for stage in (2,3,4):
            f=json.loads((ROOT/f'configs/SideMoveStage{stage}Seeds.json').read_text())['fixtures'][0]
            q=torch.tensor(f['target'],device=self.device)
            if stage==2:
                for i,kin in enumerate(b.arms):
                    sl=slice(i*13,i*13+7);T,_=kin.fk_jac(q[None,sl])
                    q[sl]=kin.solve(q[None,sl],T[:,:3,3]+q.new_tensor([0.,-.020,0.]),T[:,:3,:3],iterations=16)[0][0]
            readies.append(q)
        if self.side_hold:readies[3]=torch.tensor(self.holding_ready,device=self.device)
        scales,stds,levers=[],[],[]
        original=b.ready.clone();original_noise=b.arm_noise_mm
        for k,ready in enumerate(readies):
            b.ready=ready;b.arm_noise_mm=(30.,15.,20.,4. if self.side_hold else 8.)[k]
            scale,std,lever=Stage1Env.calibrate_actions(b)
            if k>=2:
                hand=std.new_tensor([.020,.060,.060,.060,.060,.060] if k==2 else [.012,.040,.035,.035,.035,.035])
                if k==3 and self.side_hold:hand=std.new_tensor([.008,.020,.020,.020,.020,.020])
                for offset in (7,20):std[offset:offset+6]=hand/scale[offset:offset+6]
            scales.append(scale);stds.append(std);levers.append(lever)
        b.ready=original;b.arm_noise_mm=original_noise
        self.ready=torch.stack(readies);self.scale=torch.stack(scales)
        self.initial_std=torch.stack(stds);self.levers=torch.stack(levers)

    def enter(self,ids,stages):
        """Set skill references only. Never advance or overwrite physics."""
        b=self.base
        self.stage[ids]=stages.clone()
        if self.hold_window is not None:self.hold_window.reset(ids)
        b.age[ids]=0;b.dwell[ids]=0;b.had_push[ids]=False;b.had_receive[ids]=False
        self.opened[ids]=False
        state=b.state()
        self.start_pos[ids]=state['pos'][ids];self.goal_pos[ids]=state['pos'][ids]
        self.start_yaw[ids]=state['yaw'][ids]
        lifted=ids[self.stage[ids]==2]
        self.goal_pos[lifted,2]=state['height'][lifted]+.180
        self.initial_right_z[ids]=state['palms'][ids,1,2]

    def restore(self,states,ids,stages,source=None,index=None,group=None):
        b=self.base
        b.restore(unpack(states),ids)
        b.scene.write_data_to_sim();b.sim.forward();b.scene.update(b.physics_dt)
        self.enter(ids,stages)
        self.chain_origin[ids]=stages==0
        self.bank_source[ids]=-1 if source is None else source.to(self.device)
        self.bank_index[ids]=0 if index is None else index.to(self.device)
        self.bank_group[ids]=-1 if group is None else group.to(self.device)

    def reset(self,seed=None,ids=None,fixed_stage=None):
        if seed is not None:
            torch.manual_seed(seed)
            if self.banks is not None:self.banks.generator.manual_seed(seed)
        ids=torch.arange(self.num_envs,device=self.device) if ids is None else ids
        if self.banks is None:
            raise ValueError('A validated reset bank is required for training reset')
        batch=self.banks.sample(len(ids),fixed_stage)
        if self.push_starts is not None:
            chosen, history = self.push_starts.mix(batch, self.banks.generator)
        states,stage,source,index,group=batch
        self.restore(states,ids,stage.to(self.device),source,index,group)
        if self.push_starts is not None and len(chosen):
            selected = ids[chosen.to(self.device)]
            restore_history(self, selected, history.to(self.device))
            self.chain_origin[selected] = False
        return self.observation()

    def state(self):
        b=self.base
        points,force=contact_points(b.scene['box_contact'],self.num_envs,b.physics_dt)
        s=b.state((points,force))
        d2,e2,r2,a2=s2.geometry(s['pos'],s['R'],s['palms'],s['palm_R'],s['left_gap'])
        dl,el,rl,al,gap=lift.geometry(s['pos'],s['R'],s['palms'],s['palm_R'])
        for key,original,v2,vl in [('desired_palms',s['desired_palms'],d2,dl),('reach_vector',s['reach_vector'],e2,el),
                                 ('reach',s['reach'],r2,rl),('hand_orientation_error',s['hand_orientation_error'],a2,al)]:
            mask2=(self.stage==1).reshape(-1,*([1]*(original.ndim-1)))
            maskl=(self.stage>=2).reshape(-1,*([1]*(original.ndim-1)))
            s[key]=torch.where(maskl,vl,torch.where(mask2,v2,original))
        local=torch.einsum('nfki,nij->nfkj',points-b.box.data.root_pos_w[:,None,None],s['R'])
        fl=torch.einsum('nfki,nij->nfkj',force,s['R'])
        mask=((local[...,2]+.0625).abs()<.014)&(local[...,0].abs()<.185)&(local[...,1].abs()<.333)
        mask &= fl[...,2]>.25*force.norm(dim=-1)
        up=torch.where(mask,force[...,2].clamp_min(0.),0.)
        depth=[]
        for i,sign in enumerate((1.,-1.)):
            sl=slice(i*17+5,i*17+17);load=up[:,sl].sum((1,2))
            mean_y=(up[:,sl]*local[:,sl,:,1]).sum((1,2))/load.clamp_min(.001)
            depth.append(torch.where(load>.05,.320-sign*mean_y,0.))
        _,thumb=s3.side_contacts(local,fl)
        vectors=b.scene['box_contact'].data.force_matrix_w[:,0]
        rawlocal=torch.einsum('nfi,nij->nfj',vectors,s['R'])
        thumb_legacy=[]
        for i,sign in enumerate((1.,-1.)):
            raw=vectors[:,i*17+1:i*17+5];normal=(-sign*rawlocal[:,i*17+1:i*17+5,1]).clamp_min(0.)
            thumb_legacy.append(torch.where(normal>.5*raw.norm(dim=-1),normal,0.).sum(-1))
        s.update(palm_gap=gap,right_down=self.initial_right_z-s['palms'][:,1,2],
            insertion_depth=torch.stack(depth,-1),left_up_force=force[:,:17,:,2].clamp_min(0.).sum((1,2)),
            natural_open_history=self.opened.clone(),thumb_side_load=thumb,side_support_load=s['palm_load']+thumb,
            thumb_wall=torch.stack(thumb_legacy,-1),xy_drift=(s['pos'][:,:2]-self.start_pos[:,:2]).norm(dim=-1),
            height_error=s['pos'][:,2]-self.goal_pos[:,2],height_gain=s['pos'][:,2]-self.start_pos[:,2],
            yaw_error=torch.atan2(torch.sin(s['yaw']-self.start_yaw),torch.cos(s['yaw']-self.start_yaw)),
            arm_levers=self.levers[self.stage])
        goal=s['stage1_goal'].clone()
        goal2=goal.clone();goal2[:,1]=s['edge']-.075
        goal2[:,2]=s['height']+.0625*torch.cos(s['roll'])-s['com_edge']*torch.sin(s['roll'])
        s['stage1_goal']=torch.where((self.stage>=2)[:,None],self.goal_pos,torch.where((self.stage==1)[:,None],goal2,goal))
        return s

    def observation(self,s=None,probe=False):
        s=self.state() if s is None else s;b=self.base
        base=b.observation(s)[:,:-3].clone()
        base[:,137]=b.age/self.max_steps[self.stage]
        base[:,138]=b.dwell/self.dwell_required[self.stage]
        extra2=torch.stack((s['left_gap']/.05,s['right_down']/.05,s['roll']/.2,
                            s['insertion_depth'][:,0]/.05,s['insertion_depth'][:,1]/.05,self.opened.float()),-1)
        extral=torch.cat((2*self.start_pos,(s['clearance']/.10)[:,None],
            (s['platform_load']/s['weight'])[:,None],s['bottom_load']/s['weight'][:,None],
            s['palm_load']/s['weight'][:,None],s['palm_gap']/.03,(s['yaw_error']/.5)[:,None]),-1)
        onehot=torch.nn.functional.one_hot(self.stage,4).float()
        if probe:
            return [torch.cat((base[self.stage==k],*([extra2[self.stage==k]] if k==1 else [extral[self.stage==k]] if k>=2 else []),
                onehot[self.stage==k,:3] if k<2 else onehot[self.stage==k]),-1).clamp(-10,10) for k in range(4)]
        physical = torch.cat((base,extra2,extral,s['thumb_side_load']/s['weight'][:,None]),-1)
        if self.compact_adapter is not None:
            compact = self.compact_adapter.observation(self.compact_adapter.capture(self, s))
            physical = torch.cat((physical, compact), -1)
        return torch.cat((physical,onehot),-1).clamp(-10,10)

    def noise_factor(self,s=None):
        if s is None:
            b=self.base;origin=b.scene.env_origins[:,1]
            com=b.table.data.root_pos_w[:,1]-origin-.320-(b.box.data.root_pos_w[:,1]-origin)
        else:com=s['com_edge']
        x=((com+.100)/.110).clamp(0,1)
        factor=torch.where(self.stage==0,1-.8*x.square()*(3-2*x),1.)
        if self.side_hold:
            s=self.state() if s is None else s
            factor=torch.where(self.stage==3,holding.noise_factor(s),factor)
        return factor

    def advance(self,actions):
        """Advance native physics once; return the pre-handoff skill outcome."""
        b=self.base
        raw=actions*self.scale[self.stage]
        b.targets=raw.clamp(b.limits[:,0],b.limits[:,1]);b.actions=actions.clone()
        b.physics();b.age+=1;s=self.state()
        s['command_limit_excess']=(raw-b.targets).abs()
        b.had_push|=(self.stage==0)&(s['left_push']>.4)
        b.had_receive|=(self.stage==0)&(s['bottom_load'][:,1]>.5)
        self.opened|=(self.stage==1)&s2.natural_open(s)
        s['natural_open_history']=self.opened.clone()
        gates=torch.stack((s1.gates(s)[:,0]&b.had_push&b.had_receive,
            s2.success_gate(s,self.opened),s3.success_gate(s,3),lift.success_gate(s,4)),-1)
        gate=gates.gather(1,self.stage[:,None]).squeeze(1)
        b.dwell=torch.where(gate,b.dwell+1,0)
        success=b.dwell>=self.dwell_required[self.stage]
        if self.side_hold:
            hard,soft=holding.gates(s);active=self.stage==3
            held=self.hold_window.update(hard,soft,active)
            gate=torch.where(active,hard&soft,gate)
            b.dwell=torch.where(active,self.hold_window.elapsed,b.dwell)
            success=torch.where(active,held,success)
        q=b.robot.data.joint_pos[:,b.ids]
        finite=torch.isfinite(b.robot.data.joint_pos).all(-1)
        finite &= ((q>=b.limits[:,0]-.15)&(q<=b.limits[:,1]+.15)).all(-1)
        failed=torch.where(self.stage<2,s1.failure(s,finite),lift.failure(s,finite))
        timeout=b.age>=self.max_steps[self.stage]
        reward=torch.zeros(self.num_envs,device=self.device);progress=reward.clone();terms={}
        for k in range(4):
            ids=(self.stage==k).nonzero().flatten()
            if not len(ids):continue
            state={name:value[ids] for name,value in s.items()}
            arguments=(state,b.robot.data.joint_vel[ids][:,b.ids],success[ids],(failed|(timeout&~success))[ids])
            r,t=(s1.reward_v7(*arguments) if k==0 else s2.reward(*arguments) if k==1 else
                 holding.reward(*arguments) if k==3 and self.side_hold else lift.reward(*arguments,k+1))
            reward[ids]=r;progress[ids]=t['progress']
            terms[k]={name:torch.stack((value.sum(),value.square().sum(),value.new_tensor(len(ids)))).detach() for name,value in t.items()}
        return reward,success,failed,timeout,dict(state=s,gate=gate,progress=progress,terms=terms)

    def step(self,actions,with_noise_factor=False):
        old_stage=self.stage.clone()
        reward,success,failed,timeout,info=self.advance(actions)
        boundary=success|failed|timeout
        # Optional read-only transition hook: native terminal physics/history
        # must be captured before a successful handoff or an automatic reset.
        observer=getattr(self,'transition_observer',None)
        if observer is not None:observer(self,reward,success,failed,timeout,info)
        ended=boundary.nonzero().flatten()
        if len(ended):
            flags=success[ended]&~failed[ended]
            self.banks.record(old_stage[ended],self.bank_source[ended],self.bank_index[ended],flags,self.bank_group[ended])
            self.completed.append(dict(stage=old_stage[ended].cpu(),success=flags.cpu(),failed=failed[ended].cpu(),
                source=self.bank_source[ended].cpu(),group=self.bank_group[ended].cpu(),
                clearance=info['state']['clearance'][ended].cpu()))
            for k in range(3):
                ids=((old_stage==k)&success&~failed).nonzero().flatten()
                if len(ids):
                    self.banks.insert(k+1,capture(self.base,ids))
                    self.enter(ids,torch.full_like(ids,k+1))
                    self.bank_source[ids]=-1;self.bank_group[ids]=1
            final=(old_stage==3)&success&~failed
            self.chain_successes+=int((final&self.chain_origin).sum())
            resets=ended[(failed|timeout|final)[ended]&~(success[ended]&(old_stage[ended]<3)&~failed[ended])]
            if len(resets):
                self.chain_attempts+=int(self.chain_origin[resets].sum())
                self.reset(ids=resets)
        info.update(stage=old_stage,success=success,failed=failed,timeout=timeout,boundary=boundary)
        next_state = self.state() if len(ended) else info['state']
        if with_noise_factor:
            info['next_noise_factor'] = self.noise_factor(next_state)
        return self.observation(next_state),reward,boundary,info
