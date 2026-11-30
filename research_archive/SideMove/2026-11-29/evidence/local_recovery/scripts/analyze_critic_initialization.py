from pathlib import Path
import torch,sys,json
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'Ultra'))
from ar5.tasks.side_move.joint.ppo import IndependentBundle
torch.set_num_threads(2);parent=torch.load(R/'Ultra/frozen/latest.pt',map_location='cpu',weights_only=False);m=parent['manifest'];ready=torch.tensor(m['ready']);scale=torch.tensor(m['action_scale']);std=torch.stack([parent['model'][f'policies.{k}.initial_std']for k in range(4)]);b=IndependentBundle(165,ready,scale,std,42);data=torch.load(R/'reports/bc-native-mc-critic-v1/complete-mc-returns.pt',map_location='cpu',weights_only=False);held=data['env_id']%10==0;x=data['obs'][held];y=data['returns'][held];stages=x[:,-4:].argmax(-1);out={}
with torch.no_grad():
 for name,path in [('fresh_BC_critic',R/'reports/bc-native-realchain-v1/initialized.pt'),('MC_initialized_critic',R/'reports/bc-native-mc-critic-v1/initialized-with-critic.pt')]:
  model=torch.load(path,map_location='cpu',weights_only=False);b.load_state_dict(model['model']);values=torch.cat([b.value(chunk)for chunk in x.split(4096)]);out[name]={}
  for k in [2,3]:
   mask=stages==k;error=values[mask]-y[mask];out[name][str(k)]=dict(n=int(mask.sum()),actual_predicted_value_mean=float(values[mask].mean()),actual_return_mean=float(y[mask].mean()),return_RMSE=float(error.square().mean().sqrt()),R2=1-float(error.square().mean()/y[mask].var(unbiased=False)))
(R/'reports/critic-initialization-actual-predictions.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
