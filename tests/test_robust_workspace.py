import torch
from ar5.tasks.side_move.robust.workspace import sample_offsets, spatial_bins, set_workspace_domain, next_level
from ar5.tasks.side_move.robust.progress import qualifies, observe, domain_ready


def test_xyz_changes_support_height_without_translating_the_table_xy():
    offsets=sample_offsets(64,5,torch.Generator().manual_seed(17))
    fields=dict(box=torch.zeros(64,13),table=torch.zeros(64,7),qd=torch.ones(64,46))
    result=set_workspace_domain(fields,offsets,torch.tensor([.45,.2,.45]),torch.tensor([.3,.19,.6125]))
    torch.testing.assert_close(result['table'][:,:2],torch.tensor([.45,.2]).expand(64,-1))
    torch.testing.assert_close(result['box'][:,2]-result['table'][:,2],torch.full((64,),.1625))
    torch.testing.assert_close(result['box'][:,2],offsets[:,3]+.6125)
    assert set(spatial_bins(offsets).tolist())==set(range(16))
    assert (offsets[:16,3].abs()==.02).all()


def test_promotion_is_strictly_over_ninety_without_three_check_delay():
    assert not qualifies(.90,0.,1.)
    assert qualifies(.9001,.02,1.)
    assert qualifies(.91,0.,.945)
    assert not qualifies(1.,0.,.90)
    assert not qualifies(1.,.06,1.)
    assert next_level(2,range(10))==4
    assert next_level(2,range(4)) is None
    assert next_level(9,range(10)) is None


def test_stagnation_review_is_per_range_and_resets_on_real_improvement():
    history={}
    report=dict(success_rate=.8,candidates=100,entered=[100,98,80,80],stage_completions=[98,80,80,80])
    assert observe(history,2,100,report) is None
    assert observe(history,2,599,report) is None
    review=observe(history,2,600,report)
    assert review['bottleneck']=='insert' and review['reset_stage_weights'][1]==.4
    assert observe(history,4,700,report) is None
    assert observe(history,2,1000,dict(report,success_rate=.81)) is None
    assert observe(history,2,1400,report) is None
    assert observe(history,2,1500,report)['no_best_improvement_for']==500
    assert observe(history,2,2000,dict(report,success_rate=.91)) is None


def test_initialization_failure_cannot_be_fixed_by_relabeling_ppo_success():
    history={}
    report=dict(success_rate=.5,candidates=100,entered=[50]*4,stage_completions=[50]*4)
    observe(history,4,0,report)
    review=observe(history,4,500,report)
    assert review['bottleneck']=='initialization'
    assert review['reset_stage_weights'] is None


def test_sixteen_bin_partial_resets_are_balanced():
    from ar5.tasks.side_move.robust.curriculum import allocate_cells
    cursor=0;counts=torch.zeros(16,dtype=torch.long)
    for n in [1,2,7,3]*20:
        bins,cursor=allocate_cells(n,cursor,num_cells=16)
        counts+=torch.bincount(bins,minlength=16)
        assert int(counts.max()-counts.min())<=1


def test_a_missing_height_bin_cannot_be_hidden_by_high_average_coverage():
    data=dict(report=dict(counts={'4':dict(accepted=99,proposed=100)},bins_by_level={'4':16}),
              metadata=[dict(bin=i)for i in range(15)])
    assert not domain_ready(data,4)
    data['metadata'].append(dict(bin=15))
    assert domain_ready(data,4)
