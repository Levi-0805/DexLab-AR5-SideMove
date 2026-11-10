# SideMove / Stage3 Probe

The selected recipe is **`s3-v1-side`**: reproduce the original successful V1 lift, correcting its success gate to accept **real palm or thumb side-wall support**. The B06 thumb can protrude ahead of the palm, so a stable thumb-supported lift need not press both base palms against the box. Long-finger underside support, actual table clearance and a fixed **0.5-second dwell** remain mandatory.

The original **V1 U500** policy is archived at [`artifacts/SideMove/Stage3Probe/policy.pt`](../../../artifacts/SideMove/Stage3Probe/policy.pt). It passes **2,048/2,048** fresh-DR first episodes on each of **three independent seeds**, including an RTX 4070 Ti SUPER evaluation. Original U711 also passes **2,048/2,048** on a separate seed. These results certify palm-or-thumb side support; they do not claim bilateral palm contact. The [archive receipt](../../../reports/SideMoveStage3Probe-archive.json) records checkpoint identities, independent artifact evaluations and source/bank checksums.

The independent reproduction on the **RTX 4070 Ti SUPER** started with random actor/critic weights and empty optimizers. It stopped and was preserved at **U460 / 60,293,120 samples** to free the GPU for [joint SideMove training](../JointTraining/README.md). The archived policy is used only for qualification and playback; it is not loaded into the new learner. [Stage4](../Stage4Probe/README.md) remains a separate archived holding skill with its original strict palm requirement.

## Reproduce

Run from the repository root with the configured Isaac Lab interpreter.

```bash
# Rebuild the original V1 reset family when its frozen bank is unavailable.
python scripts/side_move/stage3_probe_v1_side.py build-bank --headless \
  --num-envs 512 --bank-size 8192 --seed 20261111 \
  --output outputs/sidemove/stage3-v1-side/bank

python scripts/side_move/stage3_probe_v1_side.py check --headless \
  --num-envs 32 --bank outputs/sidemove/stage3-v1-side/bank/stage3-bank.pt \
  --seed 20261111 --output outputs/sidemove/stage3-v1-side/check

# Fresh weights: no --checkpoint argument.
python scripts/side_move/stage3_probe_v1_side.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage3-v1-side/bank/stage3-bank.pt \
  --arm-noise-mm 20 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 100 --seed 20261111 \
  --output outputs/sidemove/stage3-v1-side/train

# Evaluate the archived original V1 policy with the corrected gate.
python scripts/side_move/stage3_probe_v1_side.py evaluate --headless \
  --num-envs 2048 --checkpoint artifacts/SideMove/Stage3Probe/policy.pt \
  --seed 20371111 --output outputs/sidemove/stage3-v1-side/archive-evaluation
```

The recorded 4070 reproduction reuses the **identical original 8,192-state V1 bank**, SHA-256 `76db90b01d72f1cb9394a59d539b2d7cec41150f49da046e3cdd2f3e2ceaf107`. Rebuilding reproduces the distribution; identical floating-point bank bytes across GPU models are not assumed.

## What changed

Only the side-contact component of success changes. For each hand, the sum of actual **base-palm and thumb side-wall normal force** must exceed **1.5% of box weight**, preserving V1's original contact threshold. Contact points and forces are classified in the **current box frame**. Thumb underside contact, long-finger side contact, wrist/arm contact and geometric proximity cannot substitute for this side support.

All other V1 conditions must hold simultaneously for **25 consecutive 50 Hz samples**:

- Whole oriented box clearance above **35 mm** and table load below **5% of weight**.
- Each hand's four long fingers supply more than **7% of weight**, combined above **60%**, with at least one loaded long finger per hand. Thumbs do not count toward this underside requirement.
- XY drift <220 mm, height error <150 mm around table height +180 mm, tilt <.35 rad and yaw change <.60 rad.
- Speed <.12 m/s and spin <.7 rad/s; body/arm-table load <2 N and combined hand-table load <3 N.

The dense V1 reward is unchanged: object lift cap .070, grasp cap .060, stable-support cap .035, time −.006, success +40 and failure/timeout −3. The original palm bonuses still prefer actual palm contact when attainable. The corrected success event changes the terminal bonus and episode termination. There is no potential function, new reward curriculum, action-slew cost or new controller in PPO.

## Original V1 environment and optimizer

Every source file recorded in the original V1 training manifest matches its original SHA-256. The correction lives in a separate module and entry point, preserving historical V1 and the Stage4 implementation.

Reset uses **fixture 0 of the original captured Stage2 endpoint catalog**, with common XYZ DR ±5/5/2 mm, hand jitter ±4 mrad, mass .9–1.1 kg, box friction .30–.44, gain multipliers .95–1.05 and original table friction. Loaded follower deflections are preserved. Candidates settle for 150 physics steps and must meet the original low, table-supported insertion conditions. This is the original V1 endpoint family; it is not the separate V3 pool of thousands of unmodified Stage2 terminal records. Table and box are not independently relocated to create a preclamped start.

Actor and critic remain separate **512/256/128 ELU MLPs**, with **157 observations**, `[0,0,1,0]` in both networks and **26 absolute joint-position outputs**: `q_target = clamp(action * scale, joint_limits)`. Physics/control remain **300/50 Hz**. Arm exploration retains the 20 mm Jacobian/135 mm finger-lever budget; per-hand initial standard deviations remain `[.020,.060,.060,.060,.060,.060]` rad.

Pure PPO retains actor/critic learning rates 5e-5/3e-4, gamma .995, GAE lambda .95, clip .2, five epochs, KL limit .025 and PopArt. Entropy .001 reaches zero at U500; noise ceilings move from 2× to 1.2× at U1500. No BC, LHTB, previous-policy weights or teacher actions enter training. Evaluation episodes are excluded from rolling training-success statistics. Evaluation-only rollouts skip episode-log construction after termination to avoid repeated GPU synchronization.

## Validation and history

Fresh deterministic evaluations settle and qualify new fixture DR, report every rejection, and score only the first episode. Object state/velocity/force setters are trapped after initial restoration. The archive retains the original U500 model tensors and original `s3-v1` training identity; its acceptance metadata records the revised criterion. It contains no optimizer state or private runtime paths.

The local native check passes **32/32** initial qualifications, finite observations/rewards, isolated partial reset and neural critic storage auditing. All **70 repository tests pass**, including exclusion of underside-only thumb forces and long-finger side forces from the new side-contact criterion. The [startup receipt](../../../reports/SideMoveStage3ProbeV1Side-startup.json) records the 4070 qualification, original-bank identity and fresh learner initialization.

Historical [V1](V1.md), [V2](V2.md) and [V3](V3.md) remain documented. V2's relocated preclamped reset family remains withdrawn after its [handoff audit](HANDOFF_AUDIT.md). V3 stopped at U481 / 63,045,632 samples; its [contact audit](CONTACT_AUDIT_V3.md) remains a diagnosis of the stricter palm-acquisition objective. The unfinished thumb-unloading controller search is preserved in local experiment records and is not used by this V1 reproduction.
