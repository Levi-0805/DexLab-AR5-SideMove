import torch
from ar5.tasks.side_move.robust.domain import sample_offsets, set_box_domain, spatial_bins, can_promote


def test_box_randomization_keeps_table_fixed_and_box_supported():
    fields = dict(box=torch.zeros(16, 13), table=torch.zeros(16, 7), qd=torch.ones(16, 46))
    offsets = sample_offsets(16, 2, torch.Generator().manual_seed(33))
    out = set_box_domain(fields, offsets, torch.tensor([.4525,.2,.45]), torch.tensor([.3,.19,.6125]))
    torch.testing.assert_close(out['table'][:, :3], torch.tensor([.4525,.2,.45]).expand(16,-1))
    torch.testing.assert_close(out['box'][:, :2], offsets[:, :2]+torch.tensor([.3,.19]))
    torch.testing.assert_close(out['box'][:, 2], torch.full((16,),.6125))
    assert not out['box'][:,4:6].any() and not out['box'][:,7:].any()
    assert not out['qd'].any() and fields['qd'].all()
    assert set(spatial_bins(offsets).tolist()) == set(range(8))


def test_promotion_cannot_hide_missing_workspace_coverage():
    assert not can_promote(.5, 1., 1., 0., 10)
    assert not can_promote(1., .99, .69, 0., 10)
    assert not can_promote(1., .99, .99, .06, 10)
    assert not can_promote(1., .99, .99, 0., 2)
    assert can_promote(.96, .9, .8, .02, 3)


def test_final_random_draws_do_not_repeat_forced_training_corners():
    train = sample_offsets(64, 2, torch.Generator().manual_seed(33))
    test = sample_offsets(64, 2, torch.Generator().manual_seed(34), include_corners=False)
    assert (train[:8, :2].abs() == .05).all()
    assert (test[:, :2].abs() < .05).all()


def test_domain_evaluation_counts_rejected_initializations_and_isolates_replay(monkeypatch):
    from types import SimpleNamespace
    from ar5.tasks.side_move.robust import evaluation as module
    context = SimpleNamespace(evaluating=False)
    def advance(action):
        assert context.evaluating
        return None, torch.ones(8,dtype=torch.bool), torch.zeros(8,dtype=torch.bool), torch.zeros(8,dtype=torch.bool), {'state':{}}
    env = SimpleNamespace(num_envs=8,device='cpu',stage=torch.full((8,),3),advance=advance,robust_curriculum=context)
    def fake_evaluate(e, bundle, payload, seed, **kwargs):
        assert context.evaluating
        e.advance(None)
        return dict(success_rate=1.,successes=4,candidates=4), None
    monkeypatch.setattr(module,'evaluate',fake_evaluate)
    monkeypatch.setattr(module.MotionMetrics,'observe',lambda *args:None)
    payload=dict(holdout=torch.zeros(4,512,144),holdout_groups=torch.zeros(4,512,dtype=torch.long))
    metadata=[dict(level=1,bin=i) for i in range(4)]
    domain=dict(states=torch.zeros(4,144),metadata=metadata,
                report=dict(ledger=[dict(level=1,bin=i) for i in range(8)],approach_from_home_validated=True,split='development'))
    result=module.evaluate_domain(env,None,payload,domain,3)
    assert result['success_rate']==.5 and result['conditional_success_rate']==1.
    assert result['bins']['7']['candidates']==1 and result['bins']['7']['rate']==0.
    assert not context.evaluating and env.advance is advance


def test_heldout_success_never_enters_training_predecessor_buffers():
    from types import SimpleNamespace
    from ar5.tasks.side_move.robust.curriculum import DomainCurriculum
    e=SimpleNamespace(num_envs=2,device='cpu',stage=torch.zeros(2,dtype=torch.long),
                      reset=lambda **kw:None,advance=lambda _: (None,torch.ones(2,dtype=torch.bool),torch.zeros(2,dtype=torch.bool),None,None))
    curriculum=DomainCurriculum(e,{})
    curriculum.tags.fill_(1)
    curriculum.evaluating=True
    e.advance(None)
    assert not curriculum.buffers and not curriculum.events


def test_new_push_curriculum_keeps_only_snapshots_from_successful_training_episodes(monkeypatch):
    from types import SimpleNamespace
    from ar5.tasks.side_move.robust import curriculum as module
    monkeypatch.setattr(module,'capture',lambda _,ids:torch.zeros(len(ids),144))
    monkeypatch.setattr(module,'history',lambda _,ids:torch.zeros(len(ids),12))
    state=dict(left_push=torch.ones(2),bottom_load=torch.ones(2,2)*2,weight=torch.ones(2)*10)
    terminal=[False]
    def advance(_):
        success=torch.tensor([terminal[0],False]);failed=torch.tensor([False,terminal[0]])
        return None,success,failed,torch.zeros(2,dtype=torch.bool),dict(state=state,progress=torch.ones(2)*.8)
    e=SimpleNamespace(num_envs=2,device='cpu',stage=torch.zeros(2,dtype=torch.long),
                      reset=lambda **kw:None,advance=advance,base=SimpleNamespace(had_push=torch.ones(2,dtype=torch.bool)))
    c=module.DomainCurriculum(e,{})
    c.tags.fill_(1);c.bins[:]=torch.tensor([0,1])
    e.advance(None)
    assert len(c.pending_push)==2 and not c.push_buffers
    terminal[0]=True;e.advance(None)
    assert not c.pending_push
    assert all(len(c.push_buffers[(1,0,family)])==1 for family in range(3))
    assert all(not c.push_buffers[(1,1,family)] for family in range(3))


def test_orientation_blend_handles_antipodal_quaternions():
    from ar5.tasks.side_move.robust.approach import quaternion_blend
    start=torch.tensor([[1.,0,0,0],[0.,0,0,1.]])
    result=quaternion_blend(start,-start,.5)
    torch.testing.assert_close(result,start)


def test_push_mixing_preserves_later_stage_sampling_during_reset(monkeypatch):
    from types import SimpleNamespace
    from ar5.tasks.side_move.robust import curriculum as module
    monkeypatch.setattr(module,'restore_history',lambda *_:None)
    n=128
    e=SimpleNamespace(num_envs=n,device='cpu',stage=torch.zeros(n,dtype=torch.long),
                      reset=lambda **kw:None,advance=lambda _:None,
                      banks=SimpleNamespace(mix_fraction=torch.ones(4)),
                      chain_origin=torch.ones(n,dtype=torch.bool),bank_source=torch.full((n,),-1),
                      observation=lambda:torch.zeros(n,165))
    e.restore=lambda states,ids,stages,*_:e.stage.__setitem__(ids,stages)
    data=dict(states=torch.zeros(8,144),metadata=[dict(bin=i)for i in range(8)])
    c=module.DomainCurriculum(e,{1:data})
    for cell in range(8):
        for family in range(3):c.push_buffers[(1,cell,family)]=[(torch.zeros(144),torch.zeros(12))]*8
    result=e.reset()
    assert c.push_mixed>0 and result.shape==(n,165)
    assert e.banks.mix_fraction.eq(1).all()


def test_parent_protocol_retains_recovery_resets_and_contact_noise():
    from types import SimpleNamespace
    from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol,contact_noise
    restored={}
    e=SimpleNamespace(num_envs=4,device='cpu',stage=torch.arange(4),reset=lambda **kw:None,
                      banks=SimpleNamespace(generator=torch.Generator().manual_seed(5)),
                      noise_factor=lambda state:torch.full((4,),.7),observation=lambda:torch.zeros(4,165))
    def restore(states,ids,stages,*metadata):
        for j,i in enumerate(ids.tolist()):restored[i]=float(states[j,0])
    e.restore=restore
    data=dict(actual_insert=torch.full((8192,144),2.),holding=torch.full((32,144),3.),
              stage_probabilities=[.1,.1,.5,.3],object_write_attempts=0)
    install_parent_protocol(e,data);e.reset()
    assert restored=={2:2.,3:3.}
    torch.testing.assert_close(e.banks.stage_probs(),torch.tensor([.1,.1,.5,.3]))
    state=dict(bottom_load=torch.full((4,2),.25),side_support_load=torch.full((4,2),.02),
               weight=torch.ones(4),clearance=torch.full((4,),.035),platform_load=torch.zeros(4))
    torch.testing.assert_close(e.noise_factor(state),torch.tensor([.7,.7,.3,.7]))
    state['side_support_load'][2,1]=0
    assert contact_noise(e.stage,state,torch.full((4,),.7))[2]==1


def test_small_partial_resets_cover_all_spatial_bins_without_prefix_bias():
    from ar5.tasks.side_move.robust.curriculum import allocate_cells
    cursor=0;counts=torch.zeros(8,dtype=torch.long)
    for n in [1]*24+[2,1,3,1,7,1,2,1]:
        cells,cursor=allocate_cells(n,cursor)
        counts+=torch.bincount(cells,minlength=8)
        assert int(counts.max()-counts.min())<=1
    assert counts.min()>0
