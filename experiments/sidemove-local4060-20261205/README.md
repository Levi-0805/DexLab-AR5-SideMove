# Four-stage SideMove — local RTX 4060 training snapshot

This directory preserves the Native V4 robust-pose curriculum that was migrated from the user's server GPU 6 to the local RTX 4060. It contains the exact training sources, configuration, available evaluation records and migration evidence. The experiment is separate from the whole-hand teacher variant retained elsewhere in this repository.

## Available progress and model

| Item | Verified value |
|---|---|
| Latest local status file | update 8311, curriculum level 6 |
| Latest saved resumable checkpoint | **update 8300**, 523,599,872 samples |
| Local environments / minibatch | 4096 / 8192 |
| Policy / physics frequency | 50 / 200 Hz |
| Stages | push/receive, open/insert, lift, hold |
| Expanded development full-chain evaluation, update 8300 | **115/128 = 89.84375%** |
| Original-domain regression evaluation, update 8300 | **251/256 = 98.046875%** |
| Real-robot validation | Not performed |

The expanded-domain result counts all 128 requested candidates, including unavailable initializations. Its initialization coverage is 90.625%; conditional success on qualified starts is a different metric. The full-chain result remains below the strict greater-than-90% promotion requirement. The saved configuration has `strict_stage4_palms=false`; it does not establish the later whole-hand contact objective.

The publication date, 2026-12-05, is not a live training check. Status update 8311 does not imply that weights from that update were saved. The release checkpoint is explicitly labelled update 8300. The old `exit.json` at update 7407 belonged to the pre-migration server stop and is excluded from the latest-result directory.

## Contents and release assets

- `Ultra/ar5/`, `Ultra/scripts/`, `Ultra/configs/`: frozen training source and configuration.
- `results/`: available development and original-domain evaluations, status, manifest, progression records and local log.
- `migration/`: migration and resume verification plus the original local supervisor source.
- GitHub release `sidemove-local4060-snapshot-20261205`: full update-8300 checkpoint and required robot assets, reset banks, parent policy/replay and domain banks.

The checkpoint contains model parameters, PPO optimizer state, curriculum, replay bank, promotion history and RNG states. Simulator episodes are initialized again on resume, as in the original migration workflow; this is not a bit-for-bit continuation of hidden simulator state.

## Restore

Run these commands from the repository root:

```bash
mkdir -p downloads
gh release download sidemove-local4060-snapshot-20261205 \
  --repo Levi-0805/DexLab-AR5-SideMove --dir downloads
(cd downloads && sha256sum -c sidemove-local4060-SHA256SUMS)
tar -xzf downloads/sidemove-local4060-runtime-inputs.tar.gz
mkdir -p experiments/sidemove-local4060-20261205/checkpoints
cp downloads/sidemove-local4060-iteration-8300.pt \
  experiments/sidemove-local4060-20261205/checkpoints/
```

The input archive materializes the original external symlink targets inside this experiment: `Ultra/assets`, `Ultra/artifacts/robust_v4` and `Ultra/.migration-cache`. Individual file hashes and the checkpoint hash are preserved in `results/`.

## Resume recipe

Use the same Isaac Lab 5.0-compatible environment and an available GPU. This is a documented command; publication does not execute it.

```bash
cd experiments/sidemove-local4060-20261205/Ultra
mkdir -p ../run-resume
cp ../results/parent-old-domain.json ../run-resume/
python scripts/side_move/robust_v4/train.py \
  --parent artifacts/robust_v4/parent-5073.pt \
  --train-domains artifacts/robust_v4/workspace-v1/train-v2 \
  --development-domains artifacts/robust_v4/workspace-v1/development \
  --resume ../checkpoints/sidemove-local4060-iteration-8300.pt \
  --output ../run-resume --num-envs 4096 --minibatch 8192 \
  --updates 9000 --eval-every 50 --headless --device cuda:0
```

The training script checks the frozen source and physical-input identities. For evaluation, see `Ultra/scripts/side_move/robust_v4/evaluate.py`; choose the saved curriculum level and the appropriate development or held-out domain. The runtime assets and sources were archived and checked; this publication does not claim a fresh GPU evaluation or validate portability to a different simulator version.

[GitHub snapshot release](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/tag/sidemove-local4060-snapshot-20261205).
