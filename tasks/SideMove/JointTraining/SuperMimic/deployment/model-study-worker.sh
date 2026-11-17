#!/bin/bash
# One GPU, no concurrent learners. Resume only the same frozen source/config.
set -euo pipefail
source_root="$1"
run_root="$2"
cd "$source_root"
export LD_LIBRARY_PATH="${AR5_PYTHON_ENV:?}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y ISAACSIM_ACCEPT_EULA=Y
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
python_bin="$AR5_PYTHON_ENV/bin/python"
mkdir -p "$run_root/native-check" "$run_root/online"
"$python_bin" - "$source_root" "$run_root" <<'PY'
import json, pathlib, sys
source, output = map(pathlib.Path, sys.argv[1:])
private = json.loads((source/'configs/SideMoveJointSuperMimicTaskModels.json').read_text())
shared = json.loads((source/'configs/SideMoveJointSuperMimicSharedBalanced.json').read_text())
assert {k for k in private if private[k] != shared[k]} == {'wm_scope'}
check = dict(private, check_updates=24, validation_fraction=.2)
(output/'native-check/config.json').write_text(json.dumps(check, indent=2)+'\n')
(output/'online/protocol.json').write_text(json.dumps(dict(
    pilot_updates=200, order=['private','shared'], fresh_initialization=True,
    same_gpu_sequential=True, only_config_difference='wm_scope',
    limitation='One paired online seed; early learning pilot, not convergence evidence'), indent=2)+'\n')
PY
if ! test -s "$run_root/native-check/check.json"; then
  "$python_bin" scripts/side_move/joint.py check --headless \
    --config "$run_root/native-check/config.json" --num-envs 256 \
    --output "$run_root/native-check" > "$run_root/native-check.log" 2>&1
fi
for arm in private shared; do
  config_path=configs/SideMoveJointSuperMimicTaskModels.json
  if test "$arm" = shared; then config_path=configs/SideMoveJointSuperMimicSharedBalanced.json; fi
  output="$run_root/online/$arm"
  mkdir -p "$output"
  if test -s "$output/exit.json" && "$python_bin" - "$output/exit.json" <<'PY'
import json,sys
raise SystemExit(0 if json.load(open(sys.argv[1]))['iteration'] >= 200 else 1)
PY
  then continue; fi
  resume_args=()
  if test -s "$output/latest.pt"; then resume_args=(--checkpoint "$output/latest.pt"); fi
  /usr/bin/time -f '{"wall_seconds": %e, "exit_status": %x}' -o "$output/process-time.json" \
    "$python_bin" scripts/side_move/joint.py train --headless --config "$config_path" \
    --num-envs 4096 --updates 200 --output "$output" "${resume_args[@]}" > "$run_root/online/$arm.log" 2>&1
done
"$python_bin" scripts/side_move/summarize_world_model_pilot.py --run-root "$run_root"
