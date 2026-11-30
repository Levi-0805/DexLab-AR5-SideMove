from pathlib import Path
import torch,sys,hashlib,inspect,json
r=Path(__file__).resolve().parents[1];sys.path[:0]=[str(r/'Ultra'),str(r/'scripts')]
from ar5.tasks.side_move.lift_probe import logic
from ar5.tasks.side_move.stage3_probe_v1_side import logic as side_logic
from align_lift_side_reward import install
n=3;v=lambda x:torch.full((n,),float(x));s={k:v(0)for k in ['body_force','arm_table_force','xy_drift','yaw_error','tilt','platform_load','spin','height_error']};s.update(weight=v(9.81),clearance=v(.09),speed=v(.03),bottom_load=torch.full((n,2),.35*9.81),palm_load=torch.zeros(n,2),side_support_load=torch.zeros(n,2),reach=torch.zeros(n,2),hand_table_force=torch.zeros(n,2),contact_speed=torch.zeros(n,2),command_limit_excess=torch.zeros(n,26),thumb_wall=torch.zeros(n,2));s['palm_load'][0]=.06*9.81;s['side_support_load'][:2]=.06*9.81;s['thumb_wall'][1]=.06*9.81
vel=torch.zeros(n,26);flag=torch.zeros(n,dtype=torch.bool);old,t0=logic.reward(s,vel,flag,flag,3);old4,_=logic.reward(s,vel,flag,flag,4);gate_before=hashlib.sha256(inspect.getsource(side_logic.success_gate).encode()).hexdigest();install();new,t1=logic.reward(s,vel,flag,flag,3);new4,_=logic.reward(s,vel,flag,flag,4)
assert torch.allclose(old[:1],new[:1],atol=1e-7);assert new[1]>old[1];assert torch.allclose(t1['object'][2],.25*t0['object'][2]);assert torch.equal(old4,new4);assert gate_before==hashlib.sha256(inspect.getsource(side_logic.success_gate).encode()).hexdigest()
d=dict(palm_grasp_reward_unchanged_max_error=float((old[:1]-new[:1]).abs().max()),accepted_thumb_grasp_reward_old=float(old[1]),accepted_thumb_grasp_reward_new=float(new[1]),unsupported_height_reward_multiplier=.25,extra_table_contact_income_added=False,generic_stage4_reward_bitwise_unchanged=True,original_success_function_sha256=gate_before,gates_unchanged=True,does_not_establish_training_gain=True);(r/'reports/lift-side-reward-audit.json').write_text(json.dumps(d,indent=2));print(d)
