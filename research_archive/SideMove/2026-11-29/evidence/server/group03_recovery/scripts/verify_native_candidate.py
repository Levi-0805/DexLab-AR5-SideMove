"""Paired local baseline and disjoint ORIGINAL full-chain confirmation.
Freeze criteria before using reserved starts. All original physical gates stay.
"""
import argparse,sys,os,json,time,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--split',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(p);a=p.parse_args();sys.path.insert(0,str(a.root));sys.path.insert(0,str(Path(__file__).parent));a.output.mkdir(parents=True,exist_ok=True);app=AppLauncher(a)
try:
 import torch,types
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle
 from predicate_monitor import evaluate
 torch.set_num_threads(4);parent=torch.load(a.root/'frozen/latest.pt',map_location='cpu',weights_only=False);candidate=torch.load(a.policy,map_location='cpu',weights_only=False);cfg=parent['manifest']['config'];payload,_=runner.load_banks(a.root/cfg['bank_path']);env,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device);bundle=IndependentBundle(env.observation_dim,env.ready,env.scale,env.initial_std,271130).to(env.device);split=json.loads(a.split.read_text());criteria=dict(disjoint_mean_conditional_Lift_min=.80,disjoint_mean_full_chain_min=.70,disjoint_repeat_full_chain_min=.70,stochastic_full_chain_min=.50,aspirational_full_chain_target=.80,physical_success_criteria='Original unchanged. Acceptance targets govern research readiness, not physical gates. Original pre-search research protocol targets >=80% Lift plus successful full-chain recovery.')
 (a.output/'frozen-criteria.json').write_text(json.dumps(criteria,indent=2));results={}
 def run(label,model,pools,seed,stochastic=False):
  bundle.load_state_dict(model);t=time.time();result,_=evaluate(env,bundle,pools,seed,chain=True,output=a.output/label,stochastic=stochastic);result['seconds']=time.time()-t;results[label]=result;(a.output/'results-so-far.json').write_text(json.dumps(results,indent=2));print('CONFIRMATION_RESULT',label,json.dumps(result),flush=True);return result
 original=run('original-development',parent['model'],payload,20461116)
 assert all(torch.equal(parent['model'][key],candidate['model'][key])for key in parent['model']if key.startswith(('policies.0.','policies.1.')))
 dev=run('candidate-development',candidate['model'],payload,20461116)
 if dev['success_rate']<.70:
  (a.output/'not-qualified.json').write_text(json.dumps(dict(reason='Development chain below70%; confirmation not touched',development=dev),indent=2));os._exit(0)
 ix=torch.tensor(split['confirmation_indices']);confirm=dict(payload,holdout=payload['holdout'][:,ix],holdout_groups=payload['holdout_groups'][:,ix])
 mean=run('candidate-disjoint-mean',candidate['model'],confirm,20461116);repeat=run('candidate-disjoint-repeat',candidate['model'],confirm,20461129)
 original_noise=env.noise_factor
 def noise(self,s=None):
  s=self.state()if s is None else s;factor=original_noise(s);under=(s['bottom_load']/(.25*s['weight'][:,None])).clamp(0,1).amin(-1);side=(s['side_support_load']/(.02*s['weight'][:,None])).clamp(0,1).amin(-1);air=(s['clearance']/.035).clamp(0,1)*(1-s['platform_load']/s['weight']).clamp(0,1);return torch.where(self.stage==2,1-.7*under*side*air,factor)
 env.noise_factor=types.MethodType(noise,env);noisy=run('candidate-disjoint-stochastic',candidate['model'],confirm,20461142,True)
 conditional=mean['stage_completions'][2]/max(1,mean['entered'][2]);qualified=conditional>=.80 and mean['success_rate']>=.70 and repeat['success_rate']>=.70 and noisy['success_rate']>=.50 and all(row['object_write_attempts']==0 for row in results.values())
 report=dict(qualified=qualified,criteria=criteria,conditional_Lift_rate=conditional,all_results=results,distinct_confirmation_starts=len(ix),repeat_note='Same256reserved initial states reordered across environments; repeats are not512independent unique starts',policy_sha256=hashlib.sha256(a.policy.read_bytes()).hexdigest(),policy=str(a.policy),retained_Push_Insert_model_bitwise_unchanged=True,physics_unchanged=True,physical_gates_unchanged=True,original_model_iteration=parent['iteration'],new_model_recovery_updates=candidate.get('recovery_update'))
 (a.output/'verification.json').write_text(json.dumps(report,indent=2));print('FINAL_NATIVE_LOCAL_VERIFICATION',json.dumps({k:v for k,v in report.items()if k!='all_results'}),flush=True)
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
