"""Gated whole-hand teacher transfer followed by full four-stage V4 PPO."""
import argparse,json,hashlib,os,sys,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/side_move/robust_v4')]
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent',type=Path,required=True)
p.add_argument('--hand-checkpoint',type=Path,required=True)
p.add_argument('--hand-gate',type=Path,required=True)
p.add_argument('--inputs',type=Path,default=Path('artifacts/wholehand_20261201'))
p.add_argument('--domains',type=Path,default=Path('artifacts/robust_v4/workspace-v1'))
p.add_argument('--output',type=Path,required=True)
p.add_argument('--num-envs',type=int,default=512)
p.add_argument('--minibatch',type=int,default=4096)
p.add_argument('--updates',type=int,default=1500)
p.add_argument('--eval-every',type=int,default=100)
p.add_argument('--resume',type=Path)
p.add_argument('--experimental-deterministic-teacher',action='store_true',help='User-authorized integration before stochastic teacher readiness; retains physical task gates')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a)
try:
 import torch,types,faulthandler
 faulthandler.dump_traceback_later(90,repeat=True)
 print('RESUME_STARTUP: torch ready',flush=True)
 from ar5.tasks.side_move.joint import runner
 from ar5.tasks.side_move.joint.ppo import IndependentBundle,IndependentPPO
 from ar5.tasks.side_move.joint.curriculum import PushStarts
 from ar5.tasks.side_move.robust.parent_protocol import install_parent_protocol
 from ar5.tasks.side_move.robust.curriculum import DomainCurriculum
 from ar5.tasks.side_move.robust.evaluation import evaluate_domain
 from ar5.tasks.side_move.robust.gentle import install as install_gentle
 from ar5.tasks.side_move.robust.progress import domain_ready
 from ar5.tasks.side_move.robust.workspace import next_level
 from ar5.tasks.side_move.fourfinger_training import ResidualBundle
 from ar5.tasks.side_move.wholehand import WholeHandPreparedEnv
 from ar5.tasks.side_move.wholehand_merge import WholeHandController,initialize_hand_heads
 from motor_identity_init import protect
 from align_lift_side_reward import install
 torch.set_num_threads(4);torch.manual_seed(2026120105);install()
 a.output.mkdir(parents=True,exist_ok=True)
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 gate=json.loads(a.hand_gate.read_text());assert gate['checkpoint_sha256']==sha(a.hand_checkpoint)
 teacher_modes=['deterministic'] if a.experimental_deterministic_teacher else ['deterministic','stochastic']
 assert all(gate[k]['lift_hold']/gate[k]['candidates']>.90 and gate[k]['task_speed_max_m_s']<.12 and gate[k]['settling_failures']==0 and gate[k]['object_write_attempts']==0 for k in teacher_modes)
 if a.experimental_deterministic_teacher:
  assert gate.get('experimental_user_authorized') is True
  assert gate.get('stochastic_gate_passed') is False
  print('EXPERIMENTAL_TRANSFER: deterministic teacher only; stochastic readiness not established',flush=True)
 parent=torch.load(a.parent,map_location='cpu',weights_only=False)
 cfg=dict(parent['manifest']['config'],lab_root='.migration-cache/dexgym-lab',num_envs=a.num_envs,
          actor_lr=5e-6,actor_lr_by_stage=[5e-6,8e-6,8e-6,5e-6],min_actor_lr_by_stage=[1e-7]*4,critic_lr=3e-4,minibatch=a.minibatch,epochs=3,target_kl=.02)
 print('RESUME_STARTUP: loading banks',flush=True)
 payload,receipt=runner.load_banks(ROOT/cfg['bank_path'])
 print('RESUME_STARTUP: creating environment',flush=True)
 native,payload,_=runner.setup_environment(cfg,payload,a.num_envs,a.device)
 print('RESUME_STARTUP: environment ready',flush=True)
 for name,digest in payload['physics_sha256'].items():assert sha(ROOT/name)==digest,('Physics changed',name)
 for name,digest in parent['manifest']['domain_sha256'].items():assert sha(a.domains/('train-v2' if name=='train' else 'development')/'starts.pt')==digest
 seeds=torch.load(a.inputs/'seeds.pt',map_location='cpu',weights_only=False)
 teacher_saved=torch.load(a.hand_checkpoint,map_location='cpu',weights_only=False)
 assert teacher_saved['manifest']['seed_sha256']==sha(a.inputs/'seeds.pt')
 for name,digest in teacher_saved['manifest']['source_sha256'].items():assert sha(ROOT/name)==digest,('Teacher source changed',name)
 if a.resume:
  resume_cached=torch.load(a.resume,map_location='cpu',weights_only=False)
  centers=resume_cached['manifest']['transferred_hand_targets']
  print('RESUME: retain learned model, optimizer and certified transfer centers; no teacher reinitialization',flush=True)
 else:
  # Re-execute the whole-hand teacher and collect physically executed labels.
  teacher_env=WholeHandPreparedEnv(native,seeds)
  teacher=ResidualBundle(teacher_env.observation_dim,a.device);teacher.load_state_dict(teacher_saved['model'])
  with torch.no_grad():
   teacher_env.reset(seed=2026120106,fixed_stage=2)
   alive=torch.ones(a.num_envs,dtype=torch.bool,device=a.device);wins=torch.zeros_like(alive);demo_obs=[];demo_targets=[]
   for tick in range(800):
    before=native.observation().clone();old=native.stage.clone()
    action=teacher.act(teacher_env.observation(),teacher_env.noise_factor(),True)[0]
    _,_,_,info=teacher_env.step(action,autoreset=False)
    if tick%10==0:
     chosen=(alive&info['wholehand']).nonzero().flatten()[:32]
     if len(chosen):demo_obs.append(before[chosen].cpu());demo_targets.append(native.base.targets[chosen].cpu())
    wins|=alive&info['success']&(old==3)
    alive &= ~(info['failed']|info['timeout']|wins)
    if not alive.any():break
   teacher_report=dict(candidates=a.num_envs,successes=int(wins.sum()),object_write_attempts=teacher_env.attempted_writes)
   runner.atomic_json(a.output/'teacher-recheck.json',teacher_report)
   assert float(wins.float().mean())>.90 and teacher_env.attempted_writes==0,'Whole-hand teacher failed integration recheck'
   observations=torch.cat(demo_obs).to(a.device);targets=torch.cat(demo_targets).to(a.device)
   runner.save(a.output/'teacher-demonstrations.pt',dict(observations=observations.cpu(),targets=targets.cpu(),checkpoint_sha256=sha(a.hand_checkpoint)))
  del teacher_env,teacher
 starts=torch.load(ROOT/cfg['push_starts_path'],map_location='cpu',weights_only=False)
 assert starts['joint_names']==payload['joint_names']
 native.push_starts=PushStarts(starts,.4,receipt['bank_sha256'])
 replay=torch.load(ROOT/'artifacts/robust_v4/parent-replay.pt',map_location='cpu',weights_only=False)
 install_parent_protocol(native,replay)
 gentle=parent['manifest'].get('gentle_motion')
 if gentle:install_gentle(native,gentle);native.gentle_strength=gentle.get('weight_scale',1.)
 bundle=IndependentBundle(165,native.ready,native.scale,native.initial_std,2026120105).to(a.device)
 bundle.load_state_dict(parent['model'])
 if not a.resume:
  centers=initialize_hand_heads(bundle,observations,targets,native.scale,torch.as_tensor(native.base.hand_columns,device=a.device))
  del observations,targets
 for k in (2,3):
  policy=bundle.policies[k];cols=native.base.hand_columns
  with torch.no_grad():
   policy.initial_std[cols]=.006/native.scale[k,cols]
   policy.log_std[cols]=policy.initial_std[cols].log()
 handles=[h for k in (2,3) for h in protect(bundle.policies[k])]
 control=WholeHandController(native,centers)
 def domains(path,split):
  x=torch.load(path/'starts.pt',map_location='cpu',weights_only=False)
  assert x['report']['split']==split and x['report']['model_sha256']==native.base.lab.fingerprints()
  return {k:dict(states=x['states'][torch.tensor([m['level']==k for m in x['metadata']])],
                 proposals=x['proposals'][torch.tensor([m['level']==k for m in x['metadata']])],canonical=x['canonical'],
                 metadata=[m for m in x['metadata'] if m['level']==k],report=x['report']) for k in map(int,x['report']['counts'])}
 train=domains(a.domains/'train-v2','train');development=domains(a.domains/'development','development')
 curriculum=DomainCurriculum(native,train,level=parent['level'],seed=2026120105)
 original_reset=native.reset
 def reset(self,seed=None,ids=None,fixed_stage=None):
  ids=torch.arange(self.num_envs,device=self.device) if ids is None else ids
  original_reset(seed=seed,ids=ids,fixed_stage=fixed_stage)
  if fixed_stage is None:
   selected=ids[(self.stage[ids]>=2)&(torch.rand(len(ids),device=self.device)<.30)]
   if len(selected):
    stages=self.stage[selected].clone();which=torch.randint(len(seeds['states']),(len(selected),))
    self.restore(seeds['states'][which],selected,stages)
    self.base.servo.restore(selected,seeds['servo'][which].to(self.device))
    curriculum.tags[selected]=-1;curriculum.bins[selected]=-1;self.bank_source[selected]=-9
  return self.observation()
 native.reset=types.MethodType(reset,native)
 ppo=IndependentPPO(bundle,cfg)
 source={str(q.relative_to(ROOT)):sha(q) for q in [*(ROOT/'ar5').rglob('*.py'),Path(__file__),ROOT/'scripts/side_move/robust_v4/motor_identity_init.py',ROOT/'scripts/side_move/robust_v4/align_lift_side_reward.py']}
 manifest=dict(task='wholehand-merged-experimental-v1',experimental_deterministic_teacher=a.experimental_deterministic_teacher,parent_gpu6_iteration=parent['iteration'],parent_sha256=sha(a.parent),
               hand_iteration=teacher_saved['iteration'],hand_sha256=sha(a.hand_checkpoint),hand_gate=gate,
               transferred_hand_targets=centers,arm_and_early_stage_outputs_unchanged_at_transfer=True,
               config=cfg,source_sha256=source,seed_sha256=sha(a.inputs/'seeds.pt'),
               actions=26,effective_lift_hold_actions=22,observations=165,trained_stages=[0,1,2,3],
               success='Original physical gates plus four long fingers and distal thumb side contact on both hands, natural thumb angles, slow Lift/Hold; Lift gains >4.5cm',
               handoff='Continuous physical handoff, no state replacement',physics_hz=200,policy_hz=50,
               curriculum='V4 level preserved, 40% push curriculum retained, 30% of Lift/Hold resets from measured whole-hand seeds',
               scope='Full-task integration experiment; narrow teacher gate does not establish broad workspace success',
               model_sha256=native.base.lab.fingerprints())
 start=0
 if a.resume:
  saved=resume_cached  # CPU replay buffers must match newly captured CPU states
  for key in ['parent_sha256','hand_sha256','source_sha256','seed_sha256']:assert saved['manifest'][key]==manifest[key],key
  bundle.load_state_dict(saved['model']);ppo.load_state_dict(saved['ppo']);curriculum.load_state_dict(saved['curriculum']);native.banks.load_state_dict(saved['bank']);start=saved['iteration']
 runner.atomic_json(a.output/'manifest.json',manifest)
 faulthandler.cancel_dump_traceback_later()
 print('RESUME_STARTUP: checkpoint restored',flush=True)
 stop=[False];signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
 def checkpoint(i):runner.save(a.output/'latest.pt',dict(iteration=i,model=bundle.state_dict(),ppo=ppo.state_dict(),curriculum=curriculum.state_dict(),bank=native.banks.state_dict(),manifest=manifest))
 def evaluate(domain,seed,home=False):
  previous=control.state_dict()
  try:return evaluate_domain(native,bundle,payload,domain,seed,from_home=home)
  finally:control.load_state_dict(previous)
 obs=native.reset(2026120105);began=time.time();best=-1.;best_iteration=start;latest_eval=None
 for i in range(start+1,a.updates+1):
  tick=time.time();obs,batch,terms,info,error=runner.collect(native,bundle,ppo,obs,64);stats=ppo.update(batch)
  if i==start+1:assert set(stats)=={0,1,2,3},'Not all four stages updated'
  assert torch.isfinite(obs).all() and control.attempted_writes==0
  row=dict(iteration=i,target=a.updates,phase='merged_four_stage_training',level=curriculum.level,seconds=time.time()-tick,
           elapsed=time.time()-began,stats=stats,wholehand=control.latest,critic_storage_error=error,object_write_attempts=control.attempted_writes,
           last_evaluation=latest_eval,gpu_free_mb=torch.cuda.mem_get_info()[0]/2**20)
  runner.atomic_json(a.output/'status.json',row)
  with (a.output/'metrics.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
  print('MERGED_PPO',i,'level',curriculum.level,'seconds',round(row['seconds'],2),'wholehand',control.latest,flush=True)
  native.completed.clear();curriculum.events.clear()
  if i<=2 or i%50==0 or i==a.updates or stop[0]:checkpoint(i)
  if i%a.eval_every==0 or (i==a.updates and a.updates>2):
   latest_eval=evaluate(development[curriculum.level],2026120105+curriculum.level,True)
   old=evaluate(None,2026120105+30000)
   runner.atomic_json(a.output/f'chain-{i}.json',latest_eval);runner.atomic_json(a.output/f'old-domain-{i}.json',old)
   rate=latest_eval['success_rate']
   if rate>best:best=rate;best_iteration=i
   target=next_level(curriculum.level,train)
   if rate>.90 and old['success_rate']>.90 and target is not None and domain_ready(train[target],target):
    runner.atomic_json(a.output/f'promotion-{i}.json',dict(old_level=curriculum.level,new_level=target,success=rate,old_domain=old['success_rate']))
    curriculum.level=target;best=-1.;best_iteration=i
   if i%500==0:
    adaptation=None
    if i-best_iteration>=500 or (i==500 and best<=0):
     curriculum.stage_weights[str(curriculum.level)]=[.15,.20,.50,.15]
     for k in (1,2,3):
      ppo.base_lrs[k]=min(3e-5,ppo.base_lrs[k]*1.5)
      for group in ppo.actor_opts[k].param_groups:group['lr']=min(ppo.base_lrs[k],max(group['lr'],5e-6))
     adaptation=dict(reset_stage_weights=[.15,.20,.50,.15],actor_lr_caps=ppo.base_lrs,reason='500 updates without a new full-chain best; prioritize acquisition/Lift without relaxing contact gates')
    runner.atomic_json(a.output/f'brief-{i}.json',dict(iteration=i,chain=latest_eval,old_domain=old,adaptation=adaptation))
   obs=native.observation()
  if stop[0]:break
 if a.updates==2:
  assert (ppo.actor_steps>0).all() and (ppo.critic_steps>0).all(), 'Integration needs accepted Actor and Critic updates in every stage'
 checkpoint(i);runner.atomic_json(a.output/'finished.json',dict(iteration=i,target=a.updates,interrupted=stop[0],
     accepted_actor_steps=ppo.actor_steps.tolist(),critic_steps=ppo.critic_steps.tolist()))
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
