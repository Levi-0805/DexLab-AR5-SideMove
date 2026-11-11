# SideMove SideHold v2: random initialization on RTX 4070

This run tests the latest four-stage environment and fixed reward configuration **without transferring any learned Actor, Critic, optimizer, observation-normalization history or online reset-bank history**. It is separate from the RTX 4090 fork, which transferred the original U2200 Stage1–3 learners and initialized Stage4 anew.

The original 4070 learner was stopped normally and preserved at **U2531 / 663,486,464 transitions**. The new run is `sidemove-joint-sidehold-random-20261111-v1`, with 4,096 environments. The 4090 learner and its existing inference service remain running.

## Controlled configuration

[`configs/SideMoveJointSideHoldRandom.json`](../../../../../configs/SideMoveJointSideHoldRandom.json) differs from the 4090 SideHold v2 configuration **only in the initialization description**. Seed 20261116, all numerical PPO hyperparameters, network architecture, rewards, success/dwell criteria, exploration calibration, annealing and evaluation intervals are identical. Four private Actors, four private Critics and eight Adam optimizers start fresh. All four sample/annealing counters, success histories and online policy reservoirs start at zero.

The existing validated simulator reset-state bank is intentionally retained. It contains physical predecessor terminal states, including measured Stage3 terminal poses and motor targets. The declared ready-pose output biases and calibrated Gaussian deviations also remain part of the task initialization. These are physical priors, not transferred neural-network weights, BC or replayed teacher actions. This experiment isolates learned-policy initialization rather than rebuilding the task's physical initial-state distribution.

## Run and verify

```bash
# Fresh initialization: neither --checkpoint nor --fork-from.
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointSideHoldRandom.json --num-envs 4096 \
  --output outputs/sidemove/joint-sidehold-random/train

python scripts/side_move/verify_random_init.py \
  --checkpoint outputs/sidemove/joint-sidehold-random/train/initial.pt \
  --output outputs/sidemove/joint-sidehold-random/random-init-verification.json
```

The verifier independently regenerates all eight neural networks from their seeds and compares the saved U0 parameters, including checking the declared physical ready biases. It also requires eight empty Adam states, zero optimization counters, empty online reservoirs and empty success histories. An actual checkpoint containing the transferred Stage1–3 learners is rejected as a negative control. The [startup receipt](../../../../../reports/SideMoveJointSideHold-random-4070-startup.json) records this verification and the complete initialization metadata.

The isolated persistent user unit is `ar5-sidemove-joint-sidehold-random-20261111-v1.service`. Its run root is `/home/d123/dexlab-ar5-experiments/sidemove-joint-sidehold-random-20261111-v1`; the frozen source is `/home/d123/projects/DexLab-AR5-sidemove-joint-sidehold-random-20261111-v1`. User lingering is enabled. A service restart resumes only this run's own `latest.pt`; it never forks the warm 4090 policy or the stopped 4070 learner.

Every 100 updates, the run records deterministic and noisy evaluations on the same held-out skill starts, plus an uninterrupted global-start full-chain evaluation. Early success from holding-bank resets is not evidence that the random four-stage policy has learned the full task. Convergence remains to be established by those evaluations.
