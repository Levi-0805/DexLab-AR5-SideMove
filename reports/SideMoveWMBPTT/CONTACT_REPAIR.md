# SideMove Open contact repair on the RTX 4090

The Open repair was tested from the mature U4000 pure BPTT policy. Each candidate is an actual actor parameter update through a frozen world model. A matched zero and mirrored update were rolled out in fresh PhysX processes. The 512 official test fixtures were held out from dynamics fitting and candidate selection. A short four-stage run separately tests the revised joint entry point from random actors.

## What changing the controller does

The two frozen policies were evaluated with each controller on the same 256 distinct Open fixtures. The conservative slew rate was 0.03 rad per control for arm joints and 0.05 for hand joints. The calibrated slew rate was 0.08 rad per control for both. The 90th percentiles of absolute target increments measured on successful reference collection modes were 0.079 and 0.076 rad. Each control lasts 20 ms.

| Frozen actor and control | Open latch | Any complete gate | Maximum dwell | Native successes | Mean discounted return |
| --- | ---: | ---: | ---: | ---: | ---: |
| PPO reference, absolute | 256 | 256 | 15 | 256/256 | 36.558 |
| PPO reference, conservative slew | 150 | 145 | 15 | 142/256 | 20.151 |
| PPO reference, calibrated slew | 256 | 256 | 15 | 256/256 | 36.240 |
| U4000, absolute | 255 | 11 | 1 | 0/256 | 1.112 |
| U4000, conservative slew | 175 | 0 | 0 | 0/256 | -2.038 |
| U4000, calibrated slew | 158 | 0 | 0 | 0/256 | -1.307 |

## Model fitting and actor directions

Each actuator configuration used its own archive of 262,144 native transitions from 512 worlds. The PPO reference supplied the dynamics fit with positive contacts. The BPTT actor and native value function used their own matching deterministic trajectories. Contact-rich windows stayed available after online replay wrapped. Checkpoints were selected on physical gate balanced error and contact regression over 1, 8 and 16 steps. The table reports the 16-step physical readout on the fixed, contact-enriched model validation set.

| Actuator limits | Hidden width | Selected fit step out of 1,200 | True positives / positives | False positives / negatives | Box velocity component RMSE (m/s) | Readout mismatches on real end states |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conservative | 1024 | 900 | 63/64 | 48/192 | 0.058 | 0 |
| Conservative | 2048 | 600 | 63/64 | 21/192 | 0.064 | 0 |
| Calibrated | 2048 | 400 | 61/64 | 31/192 | 0.047 | 0 |

Policy validation was performed on 256 matched fixtures. Intervals are 95% percentile bootstrap intervals over fixture pairs. The native return includes the original dense reward, failure and success terms. The bootstrap weight controls the terminal value gradient in the actor update.

| Control and candidate | Forward successes | Forward episodes reaching complete gate | Forward minus zero return [95% CI] | Forward minus reverse return [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Conservative, w1024-h16-b0 | 0/256 | 0 | +0.417 [+0.251, +0.588] | +0.575 [+0.398, +0.749] |
| Conservative, w1024-h16-b.25 | 0/256 | 0 | +0.240 [+0.084, +0.405] | +0.371 [+0.198, +0.542] |
| Conservative, w1024-h16-b1 | 0/256 | 0 | +0.247 [+0.072, +0.432] | +0.488 [+0.311, +0.671] |
| Conservative, w2048-h16-b0 | 0/256 | 0 | +0.160 [+0.008, +0.320] | +0.042 [-0.132, +0.211] |
| Conservative, w2048-h16-b.25 | 0/256 | 0 | +0.063 [-0.090, +0.223] | +0.206 [+0.051, +0.364] |
| Conservative, w2048-h16-b1 | 0/256 | 0 | +0.115 [-0.015, +0.249] | +0.072 [-0.080, +0.225] |
| Conservative, w1024-h8-b0 | 0/256 | 0 | +0.270 [+0.095, +0.452] | +0.220 [+0.005, +0.425] |
| Conservative, w1024-h32-b0 | 0/256 | 0 | +0.273 [+0.119, +0.435] | +0.423 [+0.265, +0.584] |
| Calibrated, w2048-h16-b0 | 0/256 | 0 | -0.005 [-0.141, +0.138] | -0.025 [-0.172, +0.127] |
| Calibrated, prioritized starts, w2048-h16-b0-contact | 0/256 | 0 | -0.050 [-0.183, +0.082] | +0.060 [-0.068, +0.191] |
| Original absolute control, w2048-h16-b0 | 0/256 | 11 | -0.068 [-0.239, +0.105] | +0.053 [-0.102, +0.207] |

When balancing BPTT start states by contact on the calibrated archive, the 12,800 clean Open training rows offered zero qualifying post-latch bilateral states and zero recent losses of such contact. The two available strata contained 10,615 opened and 2,185 other states. Every actor step in this arm used learner data. The reset-phase distribution and sparse visitation limit what the physical success derivative can teach.

## Official native test

| Control and direction | Open latch | Bilateral after latch | Any complete gate | Maximum dwell | Native successes | Mean discounted return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conservative validation winner, zero | 371 | 25 | 0 | 0 | 0/512 | -2.024 |
| Conservative validation winner, forward | 379 | 18 | 0 | 0 | 0/512 | -1.702 |
| Conservative validation winner, reverse | 362 | 8 | 0 | 0 | 0/512 | -2.270 |
| Calibrated 2048, H16, weight 0, zero | 346 | 15 | 0 | 0 | 0/512 | -1.224 |
| Calibrated 2048, H16, weight 0, forward | 336 | 9 | 0 | 0 | 0/512 | -1.248 |
| Calibrated 2048, H16, weight 0, reverse | 340 | 12 | 0 | 0 | 0/512 | -1.346 |

Conservative w1024-h16-b0 had a forward-minus-zero return of +0.322 [+0.201, +0.446] and a forward-minus-reverse return of +0.568 [+0.458, +0.678].

Calibrated w2048-h16-b0 had a forward-minus-zero return of -0.024 [-0.122, +0.069] and a forward-minus-reverse return of +0.099 [+0.011, +0.184].

On the calibrated forward policy, 9 of 512 episodes bore weight on both hands after opening, for 14 qualifying load frames. Of these, 14 missed the gap interval, 13 exceeded the linear speed threshold, 6 exceeded angular speed and 10 missed the collision limits. One frame can miss several criteria. Open requires all criteria to hold for 15 consecutive controls.

The conservative forward update increased discounted return while episodes reaching bilateral load after the latch fell from 25 to 18. Increasing the network width reduced gate false positives on its contact-enriched validation set. Neither change yielded a complete Open on the official fixtures. The absolute-control ablation preserved the original U4000 controller and still gave a maximum dwell of one on 256 validation starts before and after the update.

The next experiment should branch native trajectories at the learner's own opening latch and vary left-hand insertion and right-hand lowering. Score the resulting states by bilateral load, the 20–65 mm gap and the 0.08 m/s and 0.5 rad/s speed limits. A native increase in consecutive qualifying frames and completions on held-out fixtures would justify a longer joint run and a comparison with PPO at equal success.

## Joint training and scope

The calibrated joint learner used four random actors, a fitted dynamics checkpoint, 512 worlds and 16 learner updates. It collected 262,144 native transitions. Its accepted actor-update counts in Push, Open, Lift, Hold order were [0, 2, 8, 8] and it ran 0 PPO updates. The native U16 stage scores were Push 0/128, Open 0/128, Lift 0/128, Hold 114/128.

Wall-clock comparison with PPO requires reaching the same native stage and chain success thresholds from the same training budget. The directional trials warm-started from U4000. The short joint check and concurrent diagnostic processes do not establish a time-to-success speedup. All experiment services were finite. The original inference process stayed online.

The measurement file records each model and candidate, fixture and restored-physics hashes, action displacement, native outcomes, contact thresholds and uncertainty intervals. [Measurements](contact-repair.json) · [Reproduction](../../tasks/SideMove/JointTraining/SuperMimic/CONTACT_BPTT.md)
