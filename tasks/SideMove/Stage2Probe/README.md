# SideMove / Stage2 Probe

Learn **right-hand lowering → natural left gap → left long-finger insertion and bilateral underside support**. This is an isolated skill trained with one fixed reward and fresh random actor/critic weights. The fixed recipe is `s2-v2`. It reuses the published Stage1 R7 physics, 26 absolute joint targets and PPO implementation. Neither Stage1 policy weights nor reference actions enter training.

## Reproduce

Use an Isaac Lab Python interpreter from the repository root. Run validation before building a bank and starting training.

```bash
python scripts/side_move/stage2_probe.py validate --headless \
  --num-envs 32 --seed 20261110 \
  --output outputs/sidemove/stage2/validation

python scripts/side_move/stage2_probe.py check --headless \
  --num-envs 32 --output outputs/sidemove/stage2/check

python scripts/side_move/stage2_probe.py build-bank --headless \
  --num-envs 512 --bank-size 8192 --seed 20261110 \
  --output outputs/sidemove/stage2/bank

# A new random policy; no --checkpoint argument.
python scripts/side_move/stage2_probe.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage2/bank/stage2-bank.pt \
  --arm-noise-mm 15 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 100 --seed 20261110 \
  --output outputs/sidemove/stage2/train

python scripts/side_move/stage2_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint outputs/sidemove/stage2/train/best.pt \
  --seed 20361110 --output outputs/sidemove/stage2/evaluation
```

`validate` is an independent, smooth IK feasibility controller. Its actions are never consumed by PPO. Only robot joints are commanded after reset; validation traps box pose/velocity/force writes. `check` tests finite observations/rewards, isolated partial reset and correct neural critic storage. Training records source hashes, a fresh-start receipt, individual weighted reward statistics, periodic first-episode evaluations and TensorBoard logs.

## Endpoint initial-state bank

The current probe uses a **generated endpoint family**, rather than a measured Stage1-policy handoff distribution. The right hand is already underneath, the box COM is beyond the edge, the left hand is at the side and the table still supports the box. `configs/SideMoveStage2Seeds.json` contains reference-derived geometric fixtures. Fixture 0 is the active basis: both hands and box move another 20 mm right through reset-only IK, while the table stays in place. This avoids closing the gap when the receiver adjusts its contact.

Candidates randomize common XYZ placement by ±4/4/1 mm, hand targets by ±4 mrad, box mass to .9–1.1 kg, box friction to .30–.40, PD gains to .95–1.05, and table static/dynamic friction to .32–.38/.27–.33. All **8,192 accepted states** are simulated for **450 physics steps (1.5 s)** and must pass the initial gate: COM 8–65 mm past the edge; left gap below 15 mm; tilt below .1 rad; right underside load above 10% of weight with at least one long finger; negligible left underside load; table load above 20% of weight; low speed and forbidden contacts. Invalid candidates are rejected, and the rejection count is logged.

Fresh evaluation repeats this settling and qualification independently. Reports include every candidate, the number rejected, and the success denominator of qualified starts. They measure this endpoint family; they do not establish end-to-end Stage1-to-Stage2 performance.

## Network and control

Actor and critic are separate **512/256/128 ELU MLPs**, each receiving the same **150-dimensional state**, including `[0,1,0]`. Additional Stage2 inputs describe gap, right-hand lowering, roll, contact-centroid depth and natural-opening history. Both networks observe the stage label.

Actions are raw Gaussian absolute positions relative to robot zero: `q_target = clamp(action * scale, limits)`. Ready posture initializes only the output bias and resets. The 15 mm aggregate arm exploration budget is recalibrated at the endpoint posture using each arm Jacobian and the same 135 mm finger lever as Stage1. Stage1's near-edge noise fade is disabled for this skill; otherwise it would unnecessarily suppress exploration throughout Stage2. Learnable noise bounds and entropy annealing are inherited from R7. Physics/control run at **300/50 Hz**.

PPO retains actor/critic LR 5e-5/3e-4, gamma .995, GAE lambda .95, clip .2, five epochs, KL threshold .025 and PopArt. The 2,048-environment run uses 64-step rollouts and 8,192-sample minibatches.

## One fixed reward

| Weighted group | Maximum per control step | Geometry / gate |
| --- | --- | --- |
| Lowering and object opening | .025 + .015 | Direct right lowering target at 45 mm, informative from reset; gap peaks at 40 mm and falls on either side; broad COM target 75 mm; fore-aft, yaw and pivot-height agreement; table support; no left jacking |
| Left release and insertion pose | .020 before natural opening, .040 afterwards | Cauchy distance/alignment to a clearance corridor attached to the **current box frame**: release outward, descend outside the edge, then insert |
| Long-finger underside support | .030 + .003 | Left support saturates at 12% of weight; small right support income, with no upper-load penalty |
| Stable supported endpoint | .030 | Bilateral underside loads, useful gap, table support and low object speed/spin |

There is no potential difference or action-slew cost. Time is −.006; excessive realized velocity is at most −.001. The legal-target Huber and body/arm/hand contact costs are inherited from R7. Terminal success/failure gives +40/−3. The success bonus exceeds the discounted return of indefinitely parking under the bounded dense reward.

The left corridor remains outside at local Y = .375 m while descending; its Z target changes smoothly from .120 to .0725 m as gap grows from 15 to 30 mm. It moves inward toward local Y = .340 m only as the palm descends below local Z = .105 m. This changes reward geometry, not robot actions.

The three task groups use comparable bounded scales. Reward means and standard deviations are measured on physical validation and logged throughout training; weights remain fixed during a run. Endpoint stability naturally has lower occupancy than opening and approach. No online reward normalization or phase-dependent policy replacement is applied.

## Physical success

Natural opening must first be observed with gap above 18 mm, positive roll above .04 rad, right palm lowering above 10 mm, genuine right underside support and table support, while the left hand has negligible upward/underside loading. This history is visible to both networks.

Then require **15 consecutive 50 Hz samples (0.3 s)** of:

- Left/right long-finger underside loads above **7%/10% of box weight**, at least one loaded long finger per hand, and contact centers near the middle of the bottom edge in X.
- Left gap **20–65 mm**, right palm lowering **15–85 mm**, positive roll, tilt below .23 rad and COM **4–120 mm beyond the table edge**.
- Table load above 10% of weight; box speed/spin below .08 m/s and .5 rad/s; fore-aft/yaw errors below 45 mm/.18 rad.
- Body/arm-table contact below 2 N and combined hand-table contact below 3 N.

Bottom loading is measured from actual contact points and normal forces projected into the **current box frame**, using only the four long fingers. Curved pads can carry valid underside load at the edge itself; the inward contact centroid is logged rather than treated as an invented 8 mm insertion requirement. Palm side-wall load remains observable but is not required by this insertion probe. The full requested bilateral palm-and-finger lifting grip belongs to subsequent Stage3 qualification.

## Validation scope

The final physical feasibility check passed **32/32 DR starts**, including natural opening and sustained bilateral underside support, without writing box state or applying box forces. This is a rule-controller feasibility result, **not a learned-policy success rate**. The [validation receipt](../../../reports/SideMoveStage2Probe-validation.json) and [physical trajectory/reward plot](../../../reports/figures/SideMoveStage2Probe-validation.png) record the measurements.

## Archived trained policy

The accepted policy is archived at [`artifacts/SideMove/Stage2Probe/policy.pt`](../../../artifacts/SideMove/Stage2Probe/policy.pt). It contains the actor/critic state and evaluation metadata; optimizer state and private run paths are omitted. It is an evaluation artifact, not a training-resume checkpoint.

The selected **U200** checkpoint passed **2,048/2,048 independent fresh-DR starts**, seed 20361110, with zero rejected initial states and zero failures. Its Wilson 95% lower success bound is **99.8128%**. Training was stopped and preserved at U290 / 38,010,880 samples. The source recipe remains `s2-v2`; the archive preserves its 150-dimensional observation and original three-dimensional stage one-hot.

A second fresh-DR seed, 20371110, passed **128/128** first episodes and provided actual terminal states for the separate Stage3 probe. This is measured policy success, distinct from the earlier 32/32 rule-controller feasibility test. The [archive manifest](../../../reports/SideMoveStage2Probe-archive.json) records checkpoint/source hashes and the full evaluation; the [endpoint collection receipt](../../../reports/SideMoveStage2Probe-policy-endpoints.json) records the new test.

```bash
python scripts/side_move/stage2_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint artifacts/SideMove/Stage2Probe/policy.pt \
  --seed 20371110 --output outputs/sidemove/stage2/archived-evaluation
```

The inherited asset configuration disables native self-collision, as in Stage1; contact qualification here covers measured robot-box and robot-table interactions. This probe does not claim a hardware-qualified grasp or a trained Stage1-to-Stage2 transition.
