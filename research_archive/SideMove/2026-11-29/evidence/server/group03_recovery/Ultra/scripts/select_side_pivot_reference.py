"""Select an unchanged physical prefix and report actual grip qualification."""
import argparse,json,math,hashlib,shutil
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('report',type=Path);p.add_argument('--env',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=json.loads(a.trace.read_text());report=json.loads(a.report.read_text());n=len(report['parameters']);ix=a.env;assert report['no_training'] and report['success'][ix] and not report['object_write_attempts'];first=next(i for i,r in enumerate(rows) if r['holding'][ix]>=150);end=min(first+25,len(rows)-1);selected=[]
 for row in rows[:end+1]:
  x={key:({s:[z[ix]] for s,z in value.items()} if isinstance(value,dict) and key!='joint_names' else [value[ix]] if isinstance(value,list) and len(value)==n else value) for key,value in row.items()};selected.append(x)
 cfg=report['parameters'][ix];tail=selected[-150:];pre=[r for r in selected if r['phase'][0]<=3];opening=[r for r in selected if r['phase'][0]==4];bottom=np.array([r['bottom_load'][0] for r in tail]);palm=np.array([r['palm_load'][0] for r in tail]);fingers=np.array([r['finger_count'][0] for r in tail]);route=max(r['clearance'][0] for r in pre)<.01 and max(r['left_gap'][0] for r in opening)>.025
 qual=dict(robot='AR5+B06',box_mass_kg=1.,policy_hz=50,physics_hz=300,reference_only=True,selected_env=ix,source_trace=str(a.trace),source_trace_sha256=hashlib.sha256(a.trace.read_bytes()).hexdigest(),first_three_second_hold_t=rows[first]['t'],selected_end_t=selected[-1]['t'],prefix_frames=len(selected),natural_opening_route_qualified=route,natural_left_gap_peak_m=max(r['left_gap'][0] for r in opening),max_tilt_deg=max(r['tilt'][0] for r in selected)*180/math.pi,last3s_bottom_force_min_N=bottom.min(0).tolist(),last3s_bottom_force_mean_N=bottom.mean(0).tolist(),last3s_palm_force_min_N=palm.min(0).tolist(),last3s_palm_force_mean_N=palm.mean(0).tolist(),last3s_loaded_finger_min=fingers.min(0).tolist(),last3s_clearance_min_m=min(r['clearance'][0] for r in tail),last3s_platform_force_max_N=max(r['platform_load'][0] for r in tail),max_nonhand_box_force_N=max(r['body_force'][0] for r in selected),max_arm_platform_force_N=max(r['arm_table_force'][0] for r in selected),physical_rule_hold_success=True,full_requested_grip_qualified=bool(route and (fingers>=4).all() and (palm>.20).all()),note='This selected physical example is not an RL policy or a robustness success-rate estimate. Full requested grip additionally requires all four fingers loaded and both palms in real wall contact throughout the last3s.')
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'selected_trace.json').write_text(json.dumps(selected)+'\n');(a.output/'parameters.json').write_text(json.dumps([cfg],indent=2)+'\n');(a.output/'quantitative_summary.json').write_text(json.dumps(qual,indent=2)+'\n')
 result=json.loads(json.dumps(report))
 for key in ['parameters','initial_box','platform_center','right_platform_edge_y','success','failed','final_phase','max_arm_speed_ratio','max_arm_effort_ratio']:
  result[key]=[report[key][ix]]
 result['max_commanded_IK_position_error_m']={s:[v[ix]] for s,v in report['max_commanded_IK_position_error_m'].items()};result['events']=[dict(e,env=0,source_env=ix) for e in report['events'] if e['env']==ix and e['t']<=selected[-1]['t']];result['final']={k:selected[-1][k] for k in report['final']};result['failed']=[False];result['source_prefix_only']=True;result['selected_source_env']=ix;result['qualification']=qual;(a.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
 script=a.trace.parent/'executed_script.py'
 if script.exists():shutil.copy2(script,a.output/'executed_script.py')
 print(json.dumps(qual,indent=2))
if __name__=='__main__':main()
