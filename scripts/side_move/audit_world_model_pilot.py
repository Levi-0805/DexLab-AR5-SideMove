"""Check identical initialization, source and actual batch/sample budgets in A/B."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode()); digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def audit(root):
    torch.set_num_threads(2)
    paths = [root/'online'/arm for arm in ('private','shared')]
    initial = [torch.load(p/'initial.pt',map_location='cpu',weights_only=False) for p in paths]
    manifests = [json.loads((p/'manifest.json').read_text()) for p in paths]
    starts = [json.loads((p/'fresh-start-proof.json').read_text()) for p in paths]
    final = [json.loads((p/'status.json').read_text()) for p in paths]
    bundles = [tensor_digest(saved['agent']['bundle']) for saved in initial]
    differences = [k for k in manifests[0]['config'] if manifests[0]['config'][k]!=manifests[1]['config'][k]]
    member_hashes = []
    for saved in initial:
        members = []
        for k in range(len(saved['agent']['model_opts'])):
            prefix=f'members.{k}.'
            members.append(tensor_digest({name.removeprefix(prefix):v for name,v in saved['agent']['model'].items() if name.startswith(prefix)}))
        member_hashes.append(members)
    model_optimizer_counts = [[len(opt['state']) for opt in saved['agent']['model_opts']] for saved in initial]
    checks = dict(
        both_report_fresh_no_resume=all(s['random_initialization'] and s['checkpoint'] is None for s in starts),
        configuration_differs_only_in_scope=differences==['wm_scope'],
        policy_critic_and_normalizers_identical=bundles[0]==bundles[1],
        model_members_initialize_identically=len(set(sum(member_hashes,[])))==1,
        cpu_rng_identical=torch.equal(initial[0]['rng'],initial[1]['rng']),
        cuda_rng_identical=all(torch.equal(a,b) for a,b in zip(initial[0]['cuda_rng'],initial[1]['cuda_rng'])),
        bank_generator_identical=torch.equal(initial[0]['bank']['generator_state'],initial[1]['bank']['generator_state']),
        reset_bank_hash_identical=manifests[0]['bank_sha256']==manifests[1]['bank_sha256'],
        source_fingerprints_identical=manifests[0]['source_sha256']==manifests[1]['source_sha256'],
        four_vs_one_empty_model_optimizers=model_optimizer_counts==[[0,0,0,0],[0]],
        all_policy_optimizers_empty=all(not opt['state'] for saved in initial for kind in ('actor_opts','critic_opts') for opt in saved['agent'][kind]),
        actor_inputs_identical=manifests[0]['policy_input_dimensions']==manifests[1]['policy_input_dimensions']==[85,85,87,89],
        equal_native_samples=final[0]['samples']==final[1]['samples']==6553600,
        equal_total_model_batches=final[0]['wm_updates']==final[1]['wm_updates']==3200,
        equal_per_stage_model_batches=final[0]['wm_updates_by_stage']==final[1]['wm_updates_by_stage']==[800]*4,
        both_finished_pilot=final[0]['iteration']==final[1]['iteration']==200)
    report=dict(checks=checks,passed=all(checks.values()),configuration_difference=differences,
        common_bundle_sha256=bundles,initial_model_member_sha256=member_hashes,
        initial_model_optimizer_states=model_optimizer_counts,
        model_parameters=[m['world_model_parameters'] for m in manifests],
        final_model_updates=[m['wm_updates'] for m in final],
        final_samples=[m['samples'] for m in final],
        limitation='Initial physics is controlled by same fixtures/seed/world IDs; the packed simulator state is not saved in initial.pt.')
    target=root/'online/initialization-proof.json';temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(target)
    if not report['passed']:raise AssertionError({k:v for k,v in checks.items() if not v})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    result=audit(parser.parse_args().run_root)
    print(json.dumps(result['checks']))
