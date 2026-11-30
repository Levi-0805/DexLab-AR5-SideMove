"""Frozen accepted probes are used for seed-state collection, never PPO targets."""
import hashlib
from pathlib import Path
import torch
from ..stage1_probe.ppo import ActorCritic as ThreeLabelPolicy
from ..lift_probe.ppo import ActorCritic as FourLabelPolicy


class ProbeBundle:
    def __init__(self,env,paths):
        self.models=[];self.receipts=[]
        for k,path in enumerate(paths):
            path=Path(path)
            payload=torch.load(path,map_location=env.device,weights_only=False)
            ctor=ThreeLabelPolicy if k<2 else FourLabelPolicy
            args=(144 if k==0 else 150 if k==1 else 157,env.ready[k]/env.scale[k],env.initial_std[k])
            model=(ctor(*args,edge_noise_schedule=False) if k<2 else ctor(*args)).to(env.device)
            model.load_state_dict(payload['model']);model.eval()
            manifest=payload['manifest']
            error=(env.scale[k]-env.scale.new_tensor(manifest['action_scale'])).abs().max()
            if error>2e-5:raise ValueError(f'Probe {k+1} action calibration changed by {float(error)}')
            self.models.append(model)
            self.receipts.append(dict(stage=k+1,path=str(path),iteration=payload['iteration'],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),action_scale_max_error=float(error),
                training_weights_loaded_by_joint_learner=False))

    @torch.no_grad()
    def act(self,env,state=None):
        observations=env.observation(state,probe=True)
        actions=torch.empty(env.num_envs,26,device=env.device)
        for k,model in enumerate(self.models):
            ids=env.stage==k
            if ids.any():actions[ids]=model.actor(observations[k])
        return actions
