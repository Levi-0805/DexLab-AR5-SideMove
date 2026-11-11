#!/usr/bin/env bash
set -euo pipefail
repo="${AR5_HYBRID_REPO:?Set AR5_HYBRID_REPO}"
run="${AR5_HYBRID_RUN:?Set AR5_HYBRID_RUN}"
python_bin="${AR5_HYBRID_PYTHON:?Set AR5_HYBRID_PYTHON}"
cd "$repo"
mkdir -p "$run/training"
resume=()
if [[ -s "$run/training/latest.pt" ]]; then
  resume=(--checkpoint "$run/training/latest.pt")
fi
exec "$python_bin" scripts/side_move/hybrid.py train --headless --device cuda:0 \
  --config configs/SideMoveHybrid.json --num-envs 1024 \
  --output "$run/training" "${resume[@]}"
