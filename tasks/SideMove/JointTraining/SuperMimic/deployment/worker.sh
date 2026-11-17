#!/bin/bash
set -euo pipefail
umask 027
source_root="$1"
run_root="$2"
cd "$source_root"
mkdir -p "$run_root/training"
export LD_LIBRARY_PATH="${AR5_PYTHON_ENV:?Set AR5_PYTHON_ENV}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y ISAACSIM_ACCEPT_EULA=Y
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
config_path="$source_root/configs/SideMoveJointSuperMimic.json"
resume_args=()
if test -s "$run_root/training/latest.pt"; then
  resume_args=(--checkpoint "$run_root/training/latest.pt")
fi
exec "$AR5_PYTHON_ENV/bin/python" scripts/side_move/joint.py train --headless \
  --config "$config_path" --num-envs 4096 --output "$run_root/training" "${resume_args[@]}"
