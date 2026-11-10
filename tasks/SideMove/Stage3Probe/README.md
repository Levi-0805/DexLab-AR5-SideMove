# SideMove / Stage3 Probe

The current **`s3-v3`** experiment trains ordinary PPO from **unmodified, successful Stage2 policy terminal states**. It must learn palm acquisition, table unloading and lifting from that actual handoff. Initial palm force is allowed to be zero. Complete success still requires both real palms and long-finger underside support during a **fixed 0.5-second dwell**.

V3 corrects the [V2 handoff mismatch](HANDOFF_AUDIT.md). [V1](V1.md) and [V2](V2.md) are preserved historical experiments. Stage4 remains a separate archived [holding probe](../Stage4Probe/README.md).

## Reproduce

Use the configured Isaac Lab Python interpreter from the repository root. The public Stage2 artifact contains the same accepted U200 model used to collect the recorded banks.

```bash
# Train-bank DR is generated upstream by real Stage2 episodes.
python scripts/side_move/build_stage3_handoff_bank.py --headless \
  --checkpoint artifacts/SideMove/Stage2Probe/policy.pt \
  --num-envs 1024 --bank-size 8192 --seed 20461110 \
  --output outputs/sidemove/stage3-v3/bank

# Independent source seeds for held-out evaluation states.
python scripts/side_move/build_stage3_handoff_bank.py --headless \
  --checkpoint artifacts/SideMove/Stage2Probe/policy.pt \
  --num-envs 1024 --bank-size 2048 --seed 20561110 \
  --output outputs/sidemove/stage3-v3/holdout

python scripts/side_move/stage3_probe_v3.py validate --headless \
  --num-envs 32 --bank outputs/sidemove/stage3-v3/bank/stage3-bank.pt \
  --seed 20261114 --output outputs/sidemove/stage3-v3/validation

python scripts/side_move/stage3_probe_v3.py check --headless \
  --num-envs 32 --bank outputs/sidemove/stage3-v3/bank/stage3-bank.pt \
  --seed 20261114 --output outputs/sidemove/stage3-v3/check

# Random actor/critic and empty optimizers. No --checkpoint argument.
python scripts/side_move/stage3_probe_v3.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage3-v3/bank/stage3-bank.pt \
  --eval-bank outputs/sidemove/stage3-v3/holdout/stage3-bank.pt \
  --arm-noise-mm 20 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 50 --seed 20261114 \
  --output outputs/sidemove/stage3-v3/train

python scripts/side_move/stage3_probe_v3.py evaluate --headless \
  --num-envs 2048 --bank outputs/sidemove/stage3-v3/bank/stage3-bank.pt \
  --eval-bank outputs/sidemove/stage3-v3/holdout/stage3-bank.pt \
  --checkpoint outputs/sidemove/stage3-v3/train/best.pt \
  --seed 20361114 --output outputs/sidemove/stage3-v3/evaluation
```

Keep the training bank for standalone evaluation: it defines the original action calibration. The evaluation pool supplies the initial states. With 2,048 environments, each of the 2,048 held-out endpoints is scored exactly once, without replacement or rejection filtering. Evaluation episodes do not enter rolling training-success statistics.

## Exact Stage2 handoff

The recorded training bank contains **8,192 actual terminal states** from the accepted Stage2 U200 policy. Each capture occurs only after the **complete Stage2 success gate**, including natural-opening history, right-hand lowering and 15 consecutive qualifying samples. The bank stores these certificates and the measured state:

- All 46 joint positions and velocities, including loaded mimic-joint deflections.
- All 26 absolute motor targets.
- Box pose and linear/angular velocity, table pose, mass/friction and PD-gain DR parameters.

There is **no table or box relocation, reset IK, hand-target editing, velocity zeroing or injected completed grasp**. The exact captured tensors are sampled for reset. All 8,192 training records retain nonzero measured joint velocities. The table Y range remains **.1960–.2040 m**; mean initial palm loads are **0/0 N**.

DR comes entirely from the upstream Stage2 episodes: common XYZ offsets ±4/4/1 mm, hand jitter ±4 mrad, .9–1.1 kg mass, .30–.40 box friction, .95–1.05 gain multipliers, and the original table-friction ranges. Stage3 adds no new perturbation after capture. The collector starts 9,216 candidates to obtain the training bank, stops the last batch once 8,192 captures are collected, and records all batch counts. That ratio is not a complete Stage2 evaluation success rate. The separate 2,048-state holdout uses disjoint source seeds.

A checksum and provenance contract reject V2/synthetic banks, missing opening history, insufficient Stage2 dwell or transformed states. Training requires at least 8,192 certified records. The random network's output bias is initialized from one real terminal's last motor target; this changes neither the reset nor the zero-offset action mapping. No Stage2 weights or action demonstrations enter PPO optimization.

## One fixed reward

| Group | Maximum per control step | Signal |
| --- | --- | --- |
| Object lift | .050 | Direct whole-box clearance peak at 90 mm; broad pose agreement; a nonzero .35 floor permits learning before first palm contact |
| Grasp | .070 | Bilateral underside load, mean and weaker-palm load, palm-normal alignment, and geometric thumb clearance |
| Stable support | .040 | Both real palms, both underside supports, clearance, unloading and low object speed/spin |

Palm approach uses an explicit **linear distance cost**, .020 times mean residual /50 mm, capped at .040. Its slope remains informative before first contact. Thumb clearance measures real distal thumb bodies against the current palm face and current box-side normal; it guides removal of a blocking thumb without relying on an already saturated force penalty. Palm geometry uses the surface near local Y = −20 mm.

Fore-aft drift beyond 20 mm loses object-pose income. Lateral recentering is allowed through actual robot motion, while reset always retains the recorded position. A small wrist preference, capped at .006, starts below .20 rad margin. Time is −.006; success +40; failure/timeout −3. Realized-velocity cost remains capped at .001, with no action-slew penalty or potential function. Weights do not change during a run. Reward means and standard deviations are logged separately.

## Policy and exploration

Actor and critic are separate **512/256/128 ELU MLPs**, both receiving **165 observations**, including `[0,0,1,0]`. State features include current-box-frame palm geometry, contact loads, thumb clearance, wrist margin and lift progress. All 26 outputs remain **absolute joint positions relative to robot zero**: `q_target = clamp(action * scale, limits)`.

Physics/control remain **300/50 Hz**. Arm noise uses a 20 mm aggregate Jacobian/finger-lever budget; per-hand initial standard deviations are `[.012,.100,.050,.050,.050,.050]` rad. The larger thumb-flexion noise supports exploration from the actual nearly open thumb state.

PPO retains actor/critic learning rates 5e-5/3e-4, gamma .995, GAE lambda .95, clip .2, five epochs, KL limit .025 and PopArt. Only exploration schedules are extended: entropy .001 reaches zero at U1000, and noise upper bounds fall from 2× to 1.2× at U3000. There is no BC, LHTB, teacher policy inside Stage3, policy switching or holding curriculum.

## Complete success

Require **25 consecutive 50 Hz samples** of:

- Each actual base palm's side-wall normal force above **5% of box weight**.
- Each hand's long-finger underside load above **7% of weight**, combined above **60%**, and at least one loaded long finger per hand. Thumbs do not count as underside fingers.
- At least **65 mm actual height gain**, whole oriented box clearance above **35 mm**, and table load below **5% of weight**.
- Broad pose tolerances: XY drift <220 mm, height error <150 mm around reset height +100 mm, tilt <.35 rad and yaw change <.60 rad.
- Speed/spin below .12 m/s/.7 rad/s; body and arm-table load below 2 N, combined hand-table load below 3 N.

Per-hand `palm_seen` diagnostics only indicate contact events. The complete success counter requires simultaneous bilateral contact and every other condition for the full dwell.

## Validation scope

Exact/reset and indexed-reset checks pass on **32/32 samples**. Joint positions, velocities, motor targets and DR restore with **zero measured error**; box/table errors are at most about **0.00048 mm** from floating-point environment offsets. After 20 ms of holding the original targets, all 32 sampled starts retain necessary Stage2 terminal conditions, with zero palm load and genuine table support.

Finite observations/rewards, isolated partial reset and stored neural critic values pass. All **60 repository tests pass**. Native thumb-flexion and small-lift probes show informative reward changes without writing box pose/velocity/forces after the handoff. These checks **do not prove a complete palm-acquisition/lift path or a learned success rate**; the diagnostic probe has zero complete successes. PPO must learn the requested transition from the real endpoints.

The [handoff and reward validation receipt](../../../reports/SideMoveStage3ProbeV3-handoff.json) records source-bank identities and reset errors. The [startup receipt](../../../reports/SideMoveStage3ProbeV3-startup.json) records fresh random weights, empty optimizers and actual training metrics. Runtime checkpoints, banks and measurement logs remain local.

The first scheduled U50 evaluation covers **2,048/2,048 distinct held-out Stage2 endpoints** and reports **0 complete successes, 0 airborne episodes and 2,048 timeouts**. Neither palm was seen above the task contact threshold in that deterministic test. The correct handoff is restored, but the requested contact-and-lift skill is still unlearned at this early checkpoint. Training continues.
