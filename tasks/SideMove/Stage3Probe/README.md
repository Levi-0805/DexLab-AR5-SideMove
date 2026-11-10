# SideMove / Stage3 Probe

Learn a coordinated lift from a captured, successful Stage2 endpoint. Success requires the box to clear the table, bilateral long-finger underside support, and both palms against the side walls for a **fixed 0.5 seconds**. The final pose has broad tolerances. Sustained holding is a separate [Stage4 Probe](../Stage4Probe/README.md); Stage3 has no holding curriculum.

Recipe `s3-v1` uses ordinary PPO from random actor/critic weights. Stage2 contributes reset states only. No preceding policy weights, reference actions, imitation loss or teacher controller enter PPO.

The [right-palm plateau diagnosis](DIAGNOSIS.md) records the U500/U575 native measurements and training trend through U644. Lifting and left-palm contact are learned; the current recipe has not completed right-palm acquisition.

## Reproduce

Run from the repository root with the configured Isaac Lab Python interpreter.

```bash
python scripts/side_move/stage3_probe.py validate --headless \
  --num-envs 32 --seed 20261111 \
  --output outputs/sidemove/stage3/validation

python scripts/side_move/stage3_probe.py check --headless \
  --num-envs 32 --seed 20261111 \
  --output outputs/sidemove/stage3/check

python scripts/side_move/stage3_probe.py build-bank --headless \
  --num-envs 512 --bank-size 8192 --seed 20261111 \
  --output outputs/sidemove/stage3/bank

python scripts/side_move/stage3_probe.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage3/bank/stage3-bank.pt \
  --arm-noise-mm 20 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 100 --seed 20261111 \
  --output outputs/sidemove/stage3/train

python scripts/side_move/stage3_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint outputs/sidemove/stage3/train/best.pt \
  --seed 20361111 --output outputs/sidemove/stage3/evaluation
```

Omitting `--checkpoint` starts fresh weights. Logs include `fresh-start-proof.json`, source hashes, weighted reward means and standard deviations, critic storage audits, checkpoints and TensorBoard events. Each update contains 131,072 transitions. The requested deployment is the RTX 4070 Ti SUPER; the recorded launch uses the command above.

## Reset bank

The archived Stage2 U200 policy passed a second independent 128/128 fresh-DR endpoint collection. `configs/SideMoveStage3Seeds.json` preserves eight captured endpoints, including actual loaded follower-joint deflections. The current bank generator expands **fixture 0**, rather than sampling the entire endpoint catalog. This tests one endpoint family, not all Stage2 outcomes or a trained end-to-end handoff.

Reset-only IK translates both hands with the table and box by common XYZ offsets of ±5/5/2 mm. Controlled hand joints vary by ±4 mrad. Box mass is .9–1.1 kg; box friction .30–.44; PD gain multipliers .95–1.05; table static/dynamic friction .32–.38/.27–.33. Captured follower deflections are preserved, with only the corresponding active-joint jitter propagated through the mimic linkage.

Every candidate is simulated for 150 physics steps (0.5 s). Acceptance requires COM 4–140 mm beyond the table edge, left gap above 15 mm, tilt below .30 rad, speed/spin below .10 m/s/.7 rad/s, real underside support above 6% of weight and at least one long finger per hand, and low forbidden contacts. Starts must still have table loading or insufficient clearance, so an already completed lift cannot populate this bank. The recorded bank accepted **8,192/8,192** candidates. Banks for different stages are rejected by the runner.

## Network and control

Actor and critic are separate **512/256/128 ELU MLPs** with the same **157-dimensional observation** and explicit `[0,0,1,0]` label. Observations include measured joints, current box pose/velocity, table pose, relative hand geometry, contact loads, reset/goal geometry and dwell history.

All 26 actions are absolute joint positions relative to model zero: `q_target = clamp(action * scale, joint_limits)`. The ready posture initializes only the output bias. The 20 mm aggregate arm exploration budget is calibrated using the endpoint Jacobians and a 135 mm finger lever. Per-hand initial standard deviations are `[.020,.060,.060,.060,.060,.060]` rad. Physics/control run at **300/50 Hz**. Stage1's near-edge exploration fade is disabled.

PPO reuses Stage1 R7's actor/critic learning rates 5e-5/3e-4, gamma .995, GAE lambda .95, clip .2, five epochs, KL limit .025 and PopArt. Entropy coefficient .001 falls to zero over 500 updates; the learnable noise upper bound falls from 2× to 1.2× its initial value over 1,500 updates. There is no online reward reweighting or policy switching.

## Fixed reward and success

| Weighted group | Maximum per control step | Signal |
| --- | --- | --- |
| Object lift | .070 | Whole-box clearance peaks at 90 mm and decreases on either side, actual table unloading, broad XY/yaw/tilt agreement |
| Grasp | .060 | .025 underside support, .025 genuine palm loading, .010 palm-face approach in the current box frame |
| Stable support | .035 | Bilateral underside support, palm loading, clearance, unloading and low box speed/spin |

Time costs .006 per step. Excessive realized velocity costs at most .001; there is no action-slew cost or potential-difference reward. The inherited legal-target Huber and collision costs remain small. A thumb that blocks the palm has a bounded .008 clearance cost, fading as the palm becomes loaded. There is no right-hand overload penalty. Success/failure or timeout gives +40/−3. Reward group means and standard deviations are logged separately; comparable caps do not imply identical observed variance.

Success requires **25 consecutive control samples** satisfying:

- Whole oriented box clearance above **35 mm**, table load below **5% of weight**.
- Each hand carries more than **7% of weight** through at least **one of its four long fingers**; combined long-finger underside load exceeds **60% of weight**. Thumbs do not count.
- Both actual base palms carry side-wall normal load above **1.5% of weight**. Wrist adapters, finger-side contacts and proximity cannot replace this condition.
- XY drift below **220 mm**, height error below **150 mm** around table height +180 mm, tilt below **.35 rad**, yaw error below **.60 rad**.
- Speed/spin below **.12 m/s/.7 rad/s**, body and arm-table force below **2 N**, combined hand-table force below **3 N**.

All relative targets and contact classification use the **current box translation and rotation**. Height uses the box's oriented extents, not just center-of-mass height. Failure covers falling, severe tilt/drift, excessive speed/spin, and nonfinite state. Episodes last at most eight seconds.

## Validation scope

Native simulation passed **32/32 initial qualifications and 32/32 physical lifts** with the required underside support and 0.5-second motion dwell, without box state/velocity/force writes after reset. The independent IK feasibility controller only commands robot joints and is never used during PPO. Finite observations/rewards, isolated partial reset and stored neural critic values also passed; all 47 repository tests passed.

**Full palm-grip successes were 0/32 in this controller check.** Palm acquisition is still a learning objective, and the policy success gate retains both real palm contacts. The [validation receipt](../../../reports/SideMoveStage3Probe-validation.json) explicitly separates physical motion from complete grip. Training startup is recorded in the [startup receipt](../../../reports/SideMoveStage3Probe-startup.json). No learned success rate is claimed by these checks. Fresh deterministic evaluation settles and qualifies new DR states, reports rejections, and scores only the first episode.
