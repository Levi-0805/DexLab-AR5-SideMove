# SideMove / Stage1 Probe

Train one policy to push from the left, receive underneath with the right hand, and stop with the box center of mass beyond the table edge. This is the **4070 R7** recipe. The four core modules are byte-identical to the frozen training source; original hashes and task-path mapping are recorded in `configs/SideMoveStage1Probe.json`.

## Reproduce

Run from the repository root using an Isaac Lab Python interpreter. A GPU with 16 GB VRAM was used for the reported 2,048-environment experiment.

```bash
# Validate robot targets, contact sensors, isolated resets and neural critic storage.
python scripts/side_move/stage1_probe.py check --headless \
  --num-envs 32 \
  --output outputs/sidemove/stage1/check

# Create at least 8,192 physically settled, domain-randomized global initial states.
python scripts/side_move/stage1_probe.py build-bank --headless \
  --num-envs 256 --bank-size 8192 --seed 20261109 \
  --output outputs/sidemove/stage1/bank

# Fresh random actor/critic and empty optimizers; no checkpoint argument.
python scripts/side_move/stage1_probe.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage1/bank/global-bank.pt \
  --reward-version v7 --arm-noise-mm 30 --noise-schedule edge \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 100 --seed 20261109 \
  --output outputs/sidemove/stage1/train

# Deterministic mean actions; fresh DR, first episode per environment only.
python scripts/side_move/stage1_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint outputs/sidemove/stage1/train/best.pt \
  --reward-version v7 --seed 20361109 \
  --output outputs/sidemove/stage1/evaluation
```

The bank randomizes table/box placement, box yaw, robot posture, box mass/friction, table friction and PD gains. States are simulated for 60 physics steps and rejected for unstable support or invalid contacts. Evaluation generates fresh DR rather than sampling the training bank. `--video` adds a native rendered evaluation recording.

## Policy and PPO

One MLP outputs all 26 raw Gaussian absolute joint targets. Actor and critic are separate ELU networks of widths **512, 256, 128** with a **144-dimensional observation**, including the stage one-hot. There is no trajectory imitation or reference-action reward. Ready posture is only a reset posture and initial actor output bias.

Physics/control are **300/50 Hz**. The arm exploration budget is 30 mm aggregate palm/fingertip RMS, calibrated with the AR5 Jacobian and a 135 mm finger lever. Each arm scale is approximately `0.15 / effective_lever`, clipped to 0.2–1.2 rad per action unit. Hand scales are `[.4,.3,.45,.45,.45,.45]`. Near the edge, arm/hand exploration fades to 20% of its current standard deviation. The learned standard-deviation ceiling anneals from 2 to 1.2 times initialization over 1,500 updates; entropy coefficient decays from .001 to zero over 500 updates.

PPO uses actor LR 5e-5, critic LR 3e-4, gamma .995, GAE lambda .95, clip .2, joint KL threshold .025, five epochs, and PopArt value normalization. Rollouts contain 64 × 2,048 samples. Critic baseline storage is checked before every optimizer update.

## Fixed R7 reward and success

| Per-control-step term | Weight / behavior |
| --- | --- |
| Progress and box pose | .080; goal relative to the randomized table edge |
| Left pushing contact | .015; fades at the endpoint |
| Genuine right long-finger underside reception | .020; saturates at 14% of box weight, with no upper-load penalty |
| Stable endpoint | .040; 40 mm position width and speed/spin attenuation |
| Time | −.006 |
| Excess realized joint velocity | At most −.001; robot-specific limits |
| Raw target outside joint limits | .002 Huber cost, 50 mrad width |
| Forbidden body/table contact | Separate body, arm and hand contact costs |
| Terminal | +40 success; −3 failure or timeout |

There is no potential difference reward, action-slew penalty or right-hand overload penalty in R7. This reward remains fixed throughout a run. Term means and standard deviations are logged separately.

Success requires **15 consecutive control steps (0.3 s)** with COM 8–65 mm beyond the edge; right long-finger underside support above 10% of box weight and at least one loaded long finger; box speed below .08 m/s and angular speed below .5 rad/s; tilt below .14 rad; height error below 35 mm; fore-aft error below 45 mm; yaw below .18 rad; and low forbidden contacts. The episode must also have established left pushing and right receiving contacts. Drops, severe tilt, workspace escape and excessive speed terminate as failures. Success does not yet require bilateral palm side-wall loading.

## Observed result and limitations

The frozen R7 run's best checkpoint at update 1,400 passed **1,962 / 2,048 fresh-DR episodes (95.8008%; Wilson 95% lower bound 94.8429%)**, seed 20361109. This is a single training seed. The update-2,100 evaluation passed 1,900/2,048; later checkpoints are not assumed better.

The original run stopped at update 2,159 (282,984,448 samples) when its critic-cache check rejected a maximum absolute difference of 1.1444e-5. The relocated runner uses a bounded FP32/PopArt-scale-aware absolute tolerance together with the original relative tolerance and still rejects corrupted baselines. This is a runtime-audit correction; the four environment/PPO core files, actions and reward are unchanged. The accepted U1400 policy is now archived at `artifacts/SideMove/Stage1Probe/policy.pt` for evaluation and joint reset-bank collection. It is not used to initialize the joint learner.

`manifest.json`, `fresh-start-proof.json`, `metrics.jsonl`, `best.json`, periodic evaluations and TensorBoard record reproducibility and training quality. `latest.pt` preserves model and optimizer state when an owned run exits normally or receives SIGTERM.
