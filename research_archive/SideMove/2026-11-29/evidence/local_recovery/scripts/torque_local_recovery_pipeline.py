"""Local-only gated pipeline. Never accesses remote or changes a running server job."""
from pathlib import Path
import subprocess,os,time,json
r=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');py='/home/aaa/miniconda3/envs/isaaclab50/bin/python';source=r/'reports/torque-reference-development256-v3';status=r/'reports/torque-local-pipeline-status.json';e=os.environ.copy();e.update(ACCEPT_EULA='Y',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
def record(phase,**kwargs):status.write_text(json.dumps({'time':time.strftime('%F %T'),'phase':phase,'local_only':True,**kwargs},indent=2))
def run(script,out,args,sim=True):
 out=Path(out);out.mkdir(exist_ok=True);cmd=[py,str(r/'scripts'/script),*map(str,args)]+(['--headless','--device','cuda:0']if sim else []);p=subprocess.Popen(cmd,env=e,stdout=open(str(out)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True);(out/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time(),'command':cmd}));record(script,pid=p.pid,output=str(out));code=p.wait();assert code==0,(script,code)
try:
 record('waiting_for_teacher_development256');pid=json.loads((source/'launch.json').read_text())['pid']
 while Path('/proc/'+str(pid)+'/stat').exists():
  try:
   if Path('/proc/'+str(pid)+'/stat').read_text().split()[2]=='Z':break
  except FileNotFoundError:break
  time.sleep(3)
 report=json.loads((source/'result.json').read_text());assert report['candidates']==256 and report['successes']>=32 and report['object_write_attempts']==0,report
 reserved=r/'artifacts/torque-reserved-push256.pt';run('qualify_torque_reserved_push.py',r/'reports/torque-reserved-qualification',['--root',r/'torque','--proposals',r/'artifacts/torque-reserved-push-proposals.pt','--output',reserved])
 bc=r/'reports/bc-torque-realchain-v1';run('train_trajectory_bc.py',bc,['--root',r/'torque','--data',source/'successful-demonstrations.pt','--output',bc,'--profile','torque'],sim=False)
 evaluation=r/'reports/bc-torque-realchain-eval-v1';run('evaluate_torque_recovery.py',evaluation,['--root',r/'torque','--policy',bc/'initialized.pt','--output',evaluation,'--num-envs','64','--chain-only'])
 score=json.loads((evaluation/'full-chain.json').read_text());assert score['object_write_attempts']==0
 if score['successes']<20:record('needs_BC_diagnosis',bc_result=score);raise SystemExit(0)
 mc=r/'reports/bc-torque-mc-critic-v1';run('warmstart_torque_identity_critic.py',mc,['--root',r/'torque','--initializer',bc/'initialized.pt','--holding-bank',source/'qualified-predecessor-stage3.pt','--insert-bank',source/'qualified-predecessor-stage2.pt','--output',mc,'--num-envs','512'])
 ppo=r/'reports/identity-bc-mc-ppo-torque-v1';run('train_torque_identity_bc_ppo.py',ppo,['--root',r/'torque','--initializer',mc/'initialized-with-critic.pt','--physical-search',r/'reports/torque-qualified-lift-search-v1','--insert-bank',source/'qualified-predecessor-stage2.pt','--holding-bank',source/'qualified-predecessor-stage3.pt','--output',ppo,'--num-envs','1024','--updates','10','--eval-every','5','--align-lift-reward'])
 record('local_PPO_finished_needs_review_and_reserved_confirmation',output=str(ppo),reserved=str(reserved))
except BaseException as exc:
 if not isinstance(exc,SystemExit):record('pipeline_error',error=repr(exc));raise
