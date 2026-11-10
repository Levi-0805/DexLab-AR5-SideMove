# Stage3 right-palm contact plateau

The policy has learned lifting and left-palm contact, while **right-palm contact remains absent**. This is a partial grasp plateau, rather than a complete lack of learning. The [measurement receipt](../../../reports/SideMoveStage3Probe-grip-diagnosis.json) preserves checkpoint hashes, training windows, native tests and IK solutions. The [training plot](../../../reports/figures/SideMoveStage3Probe-grip-diagnosis.png) shows the different trends.

## Measured policy behavior

The training snapshot ends at U644 / 84,410,368 samples, with zero complete successes. Every update log from U201 through U644 reports exactly zero right-palm load. These update-level force fields sample the final rollout state; they are not a claim that every stochastic physics frame was inspected.

The selected U500 checkpoint's standard evaluation lifted 2,048/2,048 boxes but completed zero full-grip episodes. Independent native diagnostics then tested U500 and the newer U575 checkpoint on 128 fresh-DR starts each, with deterministic mean actions and no autoreset. Both produced **zero raw right-palm force across all 51,200 sampled control states per checkpoint**. This zero is already present in the underlying palm-body force matrix, before the task's side-wall classification.

The following U575 statistics cover seconds 4–8 of the first episode:

| Measurement | Result | Meaning |
| --- | --- | --- |
| Physical lift/underside motion gate sustained for 0.5 s | 128/128 | The lift itself is learned; this omits the required palm gate |
| Complete palm-and-finger success | 0/128 | Both palms remain mandatory |
| Left / right palm normal force | 14.95 / **0 N** | Left-palm acquisition improved since U500 |
| Right-thumb side-wall loading | 29.56 N | Another hand part carries side contact while the palm remains separated |
| Right palm-face guide-point gap | 21.48 mm | An approximate guide-point distance, not a mesh-to-mesh clearance |
| Right wrist joint 7 margin | 0.229 degrees, mean | The learned posture approaches its joint limit |
| Right wrist mean command clipped | 99.74% of late samples | This measures deterministic mean commands, not the stochastic training clipping fraction |
| Right approach reward fraction | 86.87% | The broad proxy grants most approach income without real contact |
| Remaining right approach income | At most 0.000656 per step | Small compared with already earned lift and underside income |
| Final box displacement from reset | +118.1 mm forward, +16.8 mm left, +97.0 mm up | Forward drift stays inside the reward's 140 mm zero-cost XY region |

The current distance and contact calculations use the current box translation and rotation. The contact zero is not explained by a fixed global target or the contact classifier. Neural critic storage audits remain near floating-point roundoff. Realized-velocity costs in the training logs are negligible at this plateau; increasing speed is not the missing contact mechanism.

## Reachability and loaded interventions

The archived Stage4 U400 policy provides a positive control using the same robot, object geometry and contact classification. An independent 128-start diagnostic passed **128/128 complete 3-second holds**. Its mean left/right palm loading was 107.57/35.56 N during active airborne samples. This establishes that the palm collision body and force measurement can work in the Stage4 reset family. It does not establish a Stage3 handoff.

Transforming a measured successful Stage4 palm pose into the unchanged U575 box frame admits **128/128 valid IK solutions for each arm** across a multi-seed search. A right-arm solution has a **27.2-degree minimum margin across all seven arm joints**, with position error below 1 mm and rotation error below .01 rad. The current wrist saturation is therefore not forced by arm length or joint ranges. The numerical IK result does not include loaded collision constraints.

Separate native robot-joint controls tested transitions from actual lifted policy states. Object pose, velocity and force writes were trapped after reset:

| Intervention | Starts | Outcome |
| --- | --- | --- |
| Right inward displacement 0/5/10/20/30/45 mm, crossed with unchanged or .35/.65/1.0-rad thumb target | 96 | No right-palm contact; 1.0-rad requests are clamped to the native joint limit |
| Transfer measured successful Stage4 palm geometry and hand targets | 64 | No right-palm contact; zero complete successes |
| Transfer Stage4 motor-pose geometry with 0–20 mm additional preload | 96 | No right-palm contact; zero complete successes |
| Same motor-pose transfer with box-following feedback | 96 | All trials failed; no valid full grip |
| Transfer with a comfortable IK branch and 0–16 mm preload | 96 | No valid right-palm grasp; mean late body loading 23.21 N, which violates the 2 N gate |

These are feasibility interventions, **not policy training or successful demonstrations**. Their failure means the current loaded contact transition remains unqualified. It would overstate the evidence to call this a pure reward-weight problem, or to present IK success as physical grasp success. It also does not prove that every possible loaded transition is impossible.

## Implications for a future fixed recipe

The broad approach width is 45 mm. At a 17.48 mm residual, the right hand already receives 86.9% of that approach component. Object height and underside income are near saturation, while palm contact remains a sparse event. Palm orientation and wrist joint margin appear in state or diagnostics but have no explicit orientation/margin reward. The allowed forward drift also lets the policy enter a wrist posture near its joint limit while preserving lift income.

A revised isolated probe should first demonstrate a loaded, collision-free right-palm closing path from compatible Stage2 endpoints. Its single fixed reward can then use a calibrated palm-surface approach corridor with a narrower distance scale, a palm-normal alignment signal, and a soft preference for wrist margin and limited fore-aft drift. Broad terminal pose tolerances and genuine contact success gates can remain. Merely multiplying the right-palm force reward would leave the signal zero in the measured states.

The original Stage3 PPO service, checkpoints and fixed recipe remain preserved. None of these diagnostic controllers or Stage4 policy weights were supplied to PPO.

## Repeat the measurements

Use the original recipe's checkpoints and the configured Isaac Lab Python interpreter:

```bash
python scripts/side_move/diagnose_lift_grip.py --headless \
  --stage 3 --num-envs 128 --seed 20461111 \
  --checkpoint /path/to/stage3/model-575.pt \
  --output outputs/sidemove/stage3/diagnosis

python scripts/side_move/diagnose_lift_grip.py --headless \
  --stage 4 --num-envs 128 --seed 20461112 \
  --checkpoint artifacts/SideMove/Stage4Probe/policy.pt \
  --output outputs/sidemove/stage3/stage4-control

python scripts/side_move/diagnose_lift_grip.py --headless \
  --stage 3 --mode perturb --num-envs 96 \
  --start-states outputs/sidemove/stage3/diagnosis/final-states.pt \
  --output outputs/sidemove/stage3/perturb
```

Diagnostics save full per-control-step measurements locally. Banks and measurement tensors are excluded from Git; the public receipt contains summaries and source/model identities.
