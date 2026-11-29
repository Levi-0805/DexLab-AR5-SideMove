"""Observable subphase clock for new Insert policies only; no physical edits.
Feature137 remains total stage age before natural opening, then becomes age
since the observed natural-opening event. Flag146 already distinguishes phases.
Absolute env.base.age, all gates, timeouts, physics and other stages are unchanged.
"""
import torch,types

def install(env):
 if hasattr(env,'insert_open_age'):return
 env.insert_open_age=torch.zeros(env.num_envs,dtype=torch.long,device=env.device)
 original_enter=env.enter;original_advance=env.advance;original_observation=env.observation
 def enter(self,ids,stages):
  result=original_enter(ids,stages);self.insert_open_age[ids]=0;return result
 def advance(self,actions):
  before=self.opened.clone();stage=self.stage.clone();result=original_advance(actions);new=(stage==1)&~before&self.opened;self.insert_open_age[new]=self.base.age[new];return result
 def observation(self,s=None,probe=False):
  obs=original_observation(s,probe=probe)
  if not probe:
   mask=(self.stage==1)&self.opened;obs[mask,137]=(self.base.age[mask]-self.insert_open_age[mask])/self.max_steps[1]
  return obs
 env.enter=types.MethodType(enter,env);env.advance=types.MethodType(advance,env);env.observation=types.MethodType(observation,env)
 # Include this observable history in evaluator save/restore. Its scoring and
 # physics are otherwise the original evaluator, copied with absolute imports.
 from ar5.tasks.side_move.joint import evaluation
 from torque_evaluation_phase_clock import evaluate
 evaluation.evaluate=evaluate
