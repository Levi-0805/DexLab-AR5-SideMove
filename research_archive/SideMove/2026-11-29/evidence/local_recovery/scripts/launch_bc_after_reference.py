import pathlib,time,subprocess,os,json
r=pathlib.Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');data=r/'reports/cem-reference-chain-v1/successful-demonstrations.pt'
while not (r/'reports/cem-reference-chain-v1/launch.json').exists():time.sleep(2)
pid=json.loads((r/'reports/cem-reference-chain-v1/launch.json').read_text())['pid']
while pathlib.Path(f'/proc/{pid}/cmdline').exists():
 try:
  if pathlib.Path(f'/proc/{pid}/stat').read_text().split()[2]=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
result=json.loads((data.parent/'result.json').read_text());assert result['successes']>=10,result
assert data.exists()
o=r/'reports/bc-native-realchain-v1';o.mkdir(exist_ok=True)
e=os.environ.copy();e.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1')
p=subprocess.Popen(['/home/aaa/miniconda3/envs/isaaclab50/bin/python',str(r/'scripts/train_trajectory_bc.py'),'--root',str(r/'Ultra'),'--data',str(data),'--output',str(o)],env=e,stdout=open(str(o)+'.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
(o/'launch.json').write_text(json.dumps({'pid':p.pid,'time':time.time()}))
