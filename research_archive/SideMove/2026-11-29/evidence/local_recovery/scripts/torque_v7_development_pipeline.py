"""Local follow-up only. No remote operations; independent reserve is not scored."""
from pathlib import Path
import os,time,json,subprocess
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');py='/home/aaa/miniconda3/envs/isaaclab50/bin/python';first=r/'reports/torque-reference-v7-liftv2-fullchain64';status=r/'reports/torque-v7-pipeline-status.json';e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
def record(phase,**kwargs):status.write_text(json.dumps({'time':time.strftime('%F %T'),'phase':phase,'local_only':True,**kwargs},indent=2))
def run(script,out,args,sim=True):
 out=Path(out);out.mkdir(exist_ok=True);cmd=[py,str(r/'scripts'/script),*map(str,args)]+(['--headless','--device','cuda:0']if sim else []);p=subprocess.Popen(cmd,env=e,stdout=open(str(out)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(out/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':cmd}));record(script,pid=p.pid,output=str(out));code=p.wait();assert code==0,(script,code)
try:
 record('waiting_combined_reference64');pid=json.loads((first/'launch.json').read_text())['pid']
 while Path('/proc/'+str(pid)+'/stat').exists():
  try:
   if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
  except FileNotFoundError:break
  time.sleep(3)
 result=json.loads((first/'result.json').read_text());assert result['object_write_attempts']==0
 if result['successes']<40:record('reference_needs_review',result=result);raise SystemExit(0)
 source=r/'reports/torque-reference-v7-liftv2-development256';run('validate_torque_reference_banks.py',source,['--root',r/'torque','--parameters',r/'reports/torque-carrier-v7-lift-search-v2/best.pt','--opener',r/'reports/torque-insert-cem-v1/best.pt','--insert',r/'reports/torque-clearance-reorient-insert-cem-v5/best.pt','--carrier',r/'reports/torque-joint-carrier-insert-cem-v7/best.pt','--output',source,'--num-envs','256','--development-seeds'])
 result=json.loads((source/'result.json').read_text());assert result['candidates']==256 and result['object_write_attempts']==0
 if result['successes']<96:record('broad_reference_needs_review',result=result);raise SystemExit(0)
 bc=r/'reports/bc-torque-v7-realchain-v4';run('train_trajectory_bc.py',bc,['--root',r/'torque','--data',source/'successful-demonstrations.pt','--output',bc,'--profile','torque','--steps','12000'],sim=False)
 evaluation=r/'reports/bc-torque-v7-realchain-eval-v4';run('evaluate_torque_recovery.py',evaluation,['--root',r/'torque','--policy',bc/'initialized.pt','--output',evaluation,'--num-envs','64','--chain-only'])
 score=json.loads((evaluation/'full-chain.json').read_text());assert score['object_write_attempts']==0
 if score['successes']<40:record('needs_closed_loop_distillation_repair',result=score);raise SystemExit(0)
 mc=r/'reports/bc-torque-v7-mc-critic-v2';run('warmstart_torque_identity_critic.py',mc,['--root',r/'torque','--initializer',bc/'initialized.pt','--holding-bank',source/'qualified-predecessor-stage3.pt','--insert-bank',source/'qualified-predecessor-stage2.pt','--output',mc,'--num-envs','512'])
 ppo=r/'reports/identity-bc-mc-ppo-torque-v2';run('train_torque_identity_bc_ppo.py',ppo,['--root',r/'torque','--initializer',mc/'initialized-with-critic.pt','--physical-search',r/'reports/torque-carrier-v7-lift-search-v2','--insert-bank',source/'qualified-predecessor-stage2.pt','--holding-bank',source/'qualified-predecessor-stage3.pt','--output',ppo,'--num-envs','1024','--updates','10','--eval-every','5','--align-lift-reward'])
 record('local_PPO_finished_review_before_reserved_confirmation',output=str(ppo))
except BaseException as exc:
 if not isinstance(exc,SystemExit):record('pipeline_error',error=repr(exc));raise
