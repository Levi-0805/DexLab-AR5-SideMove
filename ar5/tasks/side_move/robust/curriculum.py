"""Domain-tagged resets and real predecessor replay, independent of policy code."""
import types
from collections import defaultdict
import torch
from ..joint.state import capture
from ..joint.curriculum import history,restore_history


def allocate_cells(count,cursor,device='cpu',num_cells=8):
    """Cycle across partial resets so small batches cannot starve later bins."""
    return (torch.arange(count,device=device)+cursor)%num_cells,(cursor+count)%num_cells


class DomainCurriculum:
    def __init__(self,env,domains,level=1,seed=20261128):
        self.env,self.domains,self.level=env,domains,level
        self.generator=torch.Generator().manual_seed(seed)
        self.tags=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
        self.bins=torch.full_like(self.tags,-1)
        self.buffers=defaultdict(list);self.original_reset=env.reset;self.original_advance=env.advance
        self.push_buffers=defaultdict(list);self.pending_push={};self.push_mixed=0;self.push_eligible=0
        self.bin_cursor=0;self.reset_bin_counts=torch.zeros(max([3,*domains])+1,16,dtype=torch.long)
        self.stage_weights={}
        self.events=[];self.evaluating=False;env.robust_curriculum=self
        env.reset=types.MethodType(lambda _,*a,**kw:self.reset(*a,**kw),env)
        env.advance=types.MethodType(lambda _,actions:self.advance(actions),env)

    def reset(self,seed=None,ids=None,fixed_stage=None):
        e=self.env
        ids=torch.arange(e.num_envs,device=e.device) if ids is None else ids
        # Legacy samples retain original seeds/Push curriculum. New-domain
        # predecessor samples use separately tagged, actually executed buffers.
        fraction=e.banks.mix_fraction.clone();e.banks.mix_fraction.zero_()
        self.original_reset(seed=seed,ids=ids,fixed_stage=fixed_stage)
        e.banks.mix_fraction.copy_(fraction)
        self.tags[ids]=-1;self.bins[ids]=-1
        for i in ids.tolist():self.pending_push.pop(i,None)
        if fixed_stage is not None:return e.observation()
        new_ids=ids[torch.rand(len(ids),generator=self.generator).to(e.device)>=.4]
        if not len(new_ids):return e.observation()
        data=self.domains[self.level];metadata=data['metadata']
        num_cells=data.get('report',{}).get('bins_by_level',{}).get(str(self.level),8)
        cells,self.bin_cursor=allocate_cells(len(new_ids),self.bin_cursor,e.device,num_cells)
        for cell in range(num_cells):
            chosen=new_ids[cells==cell]
            if not len(chosen):continue
            self.reset_bin_counts[self.level,cell]+=len(chosen)
            pool=[i for i,m in enumerate(metadata) if m['bin']==cell]
            if not pool:raise RuntimeError(f'Level {self.level}, bin {cell}: no qualified starts; coverage cannot be hidden')
            destinations=torch.multinomial(torch.tensor(self.stage_weights.get(str(self.level),[.5,.25,.15,.10])),len(chosen),True,generator=self.generator)
            for stage in range(4):
                target=chosen[(destinations==stage).to(e.device)]
                if not len(target):continue
                replay=self.buffers[(self.level,cell,stage)] if stage else []
                if stage and len(replay)>=16:
                    ix=torch.randint(len(replay),(len(target),),generator=self.generator)
                    states=torch.stack([replay[int(i)]for i in ix])
                    actual_stage=stage
                else:
                    ix=torch.randint(len(pool),(len(target),),generator=self.generator)
                    states=data['states'][torch.tensor([pool[int(i)]for i in ix])]
                    actual_stage=0
                stages=torch.full((len(target),),actual_stage,dtype=torch.long,device=e.device)
                e.restore(states,target,stages,torch.full_like(stages,-5),torch.zeros_like(stages),torch.ones_like(stages))
                self.tags[target]=self.level;self.bins[target]=cell
                if actual_stage==0:
                    self.push_eligible+=len(target)
                    pools=[self.push_buffers[(self.level,cell,family)]for family in range(3)]
                    # Only new-domain snapshots from completed successful
                    # Push episodes enter this 40% curriculum. Until all three
                    # families exist, use the full measured start.
                    if min(map(len,pools))>=8:
                        mixed=target[(torch.rand(len(target),generator=self.generator)<.4).to(e.device)]
                        sampled=[]
                        for destination in mixed.tolist():
                            family=int(torch.randint(3,(1,),generator=self.generator))
                            family_pool=pools[family];row=int(torch.randint(len(family_pool),(1,),generator=self.generator))
                            sampled.append(family_pool[row])
                        if sampled:
                            e.restore(torch.stack([v[0]for v in sampled]),mixed,torch.zeros(len(mixed),dtype=torch.long,device=e.device))
                            restore_history(e,mixed,torch.stack([v[1]for v in sampled]).to(e.device))
                            e.chain_origin[mixed]=False;e.bank_source[mixed]=-6;self.push_mixed+=len(mixed)
        return e.observation()

    def advance(self,actions):
        e=self.env;stage=e.stage.clone();tags=self.tags.clone();bins=self.bins.clone()
        result=self.original_advance(actions);_,success,failed,timeout,info=result
        if self.evaluating:return result
        done=success|failed|timeout
        active=(stage==0)&(tags>=0)&~done
        if active.any():
            s=info['state'];progress=info['progress']
            masks=(s['left_push']>.4,e.base.had_push&(progress>=.55),
                   e.base.had_push&(s['bottom_load'][:,1]>.10*s['weight'])&(progress>=.75))
            for family,mask in enumerate(masks):
                selected=[i for i in (active&mask).nonzero().flatten().tolist()if family not in self.pending_push.get(i,{})]
                if selected:
                    ix=torch.tensor(selected,device=e.device);states=capture(e.base,ix);traces=history(e,ix)
                    for j,i in enumerate(selected):self.pending_push.setdefault(i,{})[family]=(states[j],traces[j],int(tags[i]),int(bins[i]))
        for i in ((stage==0)&done).nonzero().flatten().tolist():
            pending=self.pending_push.pop(i,{})
            if bool(success[i]&~failed[i]):
                for family,(state,trace,level,cell)in pending.items():
                    pool=self.push_buffers[(level,cell,family)];pool.append((state,trace))
                    if len(pool)>256:del pool[:-256]
        for source_stage in range(3):
            selected=((stage==source_stage)&success&~failed&(tags>=0)).nonzero().flatten()
            if not len(selected):continue
            states=capture(e.base,selected)
            for j,i in enumerate(selected.tolist()):
                key=(int(tags[i]),int(bins[i]),source_stage+1);self.buffers[key].append(states[j])
                if len(self.buffers[key])>1024:del self.buffers[key][:-1024]
        for i in done.nonzero().flatten().tolist():
            self.events.append(dict(stage=int(stage[i]),level=int(tags[i]),bin=int(bins[i]),success=bool(success[i]&~failed[i])))
        return result

    def state_dict(self):
        return dict(level=self.level,generator=self.generator.get_state(),buffers=dict(self.buffers),
                    push_buffers=dict(self.push_buffers),push_mixed=self.push_mixed,push_eligible=self.push_eligible,
                    bin_cursor=self.bin_cursor,reset_bin_counts=self.reset_bin_counts,stage_weights=self.stage_weights)

    def load_state_dict(self,state):
        self.level=state['level'];self.generator.set_state(state['generator'].cpu());self.buffers.update(state['buffers'])
        self.push_buffers.update(state.get('push_buffers',{}));self.push_mixed=state.get('push_mixed',0);self.push_eligible=state.get('push_eligible',0)
        self.bin_cursor=state.get('bin_cursor',0)
        counts=state.get('reset_bin_counts',self.reset_bin_counts).cpu()
        self.reset_bin_counts[:counts.shape[0],:counts.shape[1]]=counts
        self.stage_weights=state.get('stage_weights',{})
