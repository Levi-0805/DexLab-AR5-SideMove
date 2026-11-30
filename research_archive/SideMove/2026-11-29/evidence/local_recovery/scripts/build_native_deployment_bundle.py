"""Build a versioned, hash-verified deployment artifact after local qualification."""
from pathlib import Path
import json,hashlib,tarfile,time,io
R=Path(__file__).resolve().parents[1];verify=R/'reports/native-final-verification-v1/verification.json';v=json.loads(verify.read_text());assert v['qualified'] is True
files={}
for path in sorted((R/'Ultra').rglob('*')):
 if not path.is_file():continue
 rel=path.relative_to(R/'Ultra')
 if any(part in ['__pycache__','.git','.pytest_cache']for part in rel.parts)or rel.parts[:2]==('frozen','history'):continue
 files['Ultra/'+str(rel)]=path
for name in ['train_identity_bc_ppo_deploy.py','motor_identity_init.py','align_lift_side_reward.py','predicate_monitor.py','predicate_monitor_detailed.py','verify_native_candidate.py']:
 files['scripts/'+name]=R/'scripts'/name
files['checkpoints/validated-model-10.pt']=R/'reports/identity-bc-mc-ppo-native-v2/model-10.pt';files['provenance/qualified-holding-bank.pt']=R/'reports/identity-bc-mc-ppo-native-v2/qualified-holding-bank.pt';files['provenance/local-verification.json']=verify;files['provenance/confirmation-split.json']=R/'artifacts/final-confirmation-split.json';files['provenance/motor-identity-audit.json']=R/'reports/motor-identity-init-audit.json';files['provenance/side-reward-audit.json']=R/'reports/lift-side-reward-audit.json';files['provenance/paired-handoff-target-audit.json']=R/'reports/paired-handoff-target-audit.json'
for path in (R/'reports/cem-physical-grasp-v1').glob('iteration-*.pt'):files['provenance/cem/'+path.name]=path
manifest=dict(kind='Native Lift recovery v1; independent source/runtime directory',created=time.strftime('%F %T'),files={name:dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)for name,path in files.items()})
bdata=json.dumps(manifest,indent=2).encode();bundle_sha=hashlib.sha256(bdata).hexdigest();migration=dict(local_verification_qualified=True,policy_sha256=v['policy_sha256'],frozen_parent_sha256=manifest['files']['Ultra/frozen/latest.pt']['sha256'],qualified_holding_bank_sha256=manifest['files']['provenance/qualified-holding-bank.pt']['sha256'],local_verification_sha256=manifest['files']['provenance/local-verification.json']['sha256'],bundle_manifest_sha256=bundle_sha,from_research_source_sha256=json.loads((R/'reports/identity-bc-mc-ppo-native-v2/protocol.json').read_text())['research_source_sha256'],to_deployment_source_sha256={name:entry['sha256']for name,entry in manifest['files'].items()if name.startswith('scripts/')},configuration_migration=dict(local_num_envs=2048,server_num_envs=4096,local_minibatch=2048,server_minibatch=8192,epochs=3,actor_lr=3e-6,minimum_actor_lr=1e-8,original_physics_and_success_gates_unchanged=True),source_migration_reason='Add explicit CLI batch/counter controls, qualified bank reuse, generator CPU-state restoration, source migration checks and read-only detailed telemetry. No inference, reward, action or physics change.',budget='Continue within original total6000update budget; global base and historical samples assigned from final own-original checkpoint at handover. Recovery optimizer state retained; episode physics reset as on ordinary resume.',ownership='Only user own Ultra GPU6 experiment; other jobs unchanged')
assert migration['policy_sha256']==manifest['files']['checkpoints/validated-model-10.pt']['sha256']
archive=R/'transfer/native-recovery-v1.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1,dereference=True)as tar:
 for name,path in files.items():tar.add(path,arcname='native-v1/'+name,recursive=False)
 for name,data in [('bundle-manifest.json',bdata),('migration-receipt.json',json.dumps(migration,indent=2).encode())]:
  entry=tarfile.TarInfo('native-v1/'+name);entry.size=len(data);entry.mode=0o644;tar.addfile(entry,io.BytesIO(data))
receipt=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bundle_manifest_sha256=bundle_sha,files=len(files),qualified_policy_sha256=v['policy_sha256']);(R/'transfer/native-bundle-receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
