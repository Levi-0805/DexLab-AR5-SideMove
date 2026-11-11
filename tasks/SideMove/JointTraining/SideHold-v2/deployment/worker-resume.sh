#!/bin/bash
set -euo pipefail
umask 027
cd /home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2/source
exec >>/home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2/worker.log 2>&1
date --iso-8601=seconds
export LD_LIBRARY_PATH=/home/xb/envs/isaaclab/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y ISAACSIM_ACCEPT_EULA=Y
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
python3 - <<'PREFLIGHT'
import pathlib,json,hashlib,subprocess
r=pathlib.Path('/home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2')
for name,expected in json.loads((r/'expected-source.json').read_text()).items():
 if hashlib.sha256((r/'source'/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Source mismatch: '+name)
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
if not gpu.startswith('GPU-8ef39a6f-79f3-6406-aa95-a79cf8ae4aaf') or int(gpu.split(',')[1].strip())<10000:raise RuntimeError('GPU/free-memory preflight failed')
print('RESUME PREFLIGHT',gpu,flush=True)
PREFLIGHT
if test -s /home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2/training/latest.pt; then
  exec /home/xb/envs/isaaclab/bin/python scripts/side_move/joint.py train --headless --config configs/SideMoveJointSideHold.json --num-envs 4096 --checkpoint /home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2/training/latest.pt --output /home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2/training
else
  echo 'Refusing to recreate Stage4: expected the saved joint checkpoint.' >&2
  exit 1
fi
