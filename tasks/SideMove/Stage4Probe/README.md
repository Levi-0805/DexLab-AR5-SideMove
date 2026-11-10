# SideMove / Stage4 Probe

Train sustained holding as an independent skill, leaving [Stage3](../Stage3Probe/README.md) with a fixed 0.5-second lift success. Stage4 starts with a physically supported airborne box and requires **3 uninterrupted seconds** of complete bilateral palm-and-finger holding. The duration is fixed from the first update; there is no holding curriculum.

Recipe `s4-v1` uses ordinary PPO from random actor/critic weights and reuses Stage3's environment, contact measurements and PPO loop. Training on the local RTX 5060 Ti is completed and archived; Stage3 remains a separate experiment on the RTX 4070 Ti SUPER.

## Reproduce

Run from the repository root with an Isaac Lab Python interpreter.

```bash
python scripts/side_move/stage4_probe.py validate --headless \
  --num-envs 32 --seed 20261112 \
  --output outputs/sidemove/stage4/validation

python scripts/side_move/stage4_probe.py check --headless \
  --num-envs 32 --seed 20261112 \
  --output outputs/sidemove/stage4/check

python scripts/side_move/stage4_probe.py build-bank --headless \
  --num-envs 512 --bank-size 8192 --seed 20261112 \
  --output outputs/sidemove/stage4/bank

python scripts/side_move/stage4_probe.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage4/bank/stage4-bank.pt \
  --arm-noise-mm 8 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 100 --seed 20261112 \
  --output outputs/sidemove/stage4/train

python scripts/side_move/stage4_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint outputs/sidemove/stage4/train/best.pt \
  --seed 20361112 --output outputs/sidemove/stage4/evaluation
```

No `--checkpoint` is supplied when starting training. The runner records initial random weights, empty optimizer state, source hashes, weighted reward statistics, critic audits, checkpoints and TensorBoard events. Each update contains 131,072 transitions.

## Generated airborne starts

`configs/SideMoveStage4Seeds.json` stores one generated grasp selected by native simulation for stable, bilateral long-finger underside support. It begins about **111 mm above the table**, without box-table, arm-table or arm-box support. Its measured loaded joint positions and motor targets are stored separately, preserving follower deflection. It is a generated airborne family, **not a successful Stage3 policy handoff**.

The bank uses the same reset DR as Stage3: common XYZ offsets ±5/5/2 mm, hand target jitter ±4 mrad, .9–1.1 kg mass, .30–.44 box friction, .95–1.05 gain multipliers, and .32–.38/.27–.33 table friction. After 150 native physics steps, each accepted start must already be airborne, stable, genuinely supported by both hands' long fingers, and free of forbidden contacts. The recorded bank accepted **8,192/8,192** candidates.

**Palms are optional at reset and mandatory for success.** The seed has underside support but has not established both palm contacts. The policy must acquire those contacts while retaining the box. This initial distribution therefore tests grip completion plus sustained holding, rather than retention from a fully completed Stage3 grasp.

## Network and reward

Separate **512/256/128 ELU actor and critic** observe the same 157-dimensional state, including `[0,0,0,1]`. Actions remain 26 absolute joint positions relative to model zero, at 50 Hz with 300 Hz physics. Arm exploration uses an **8 mm** aggregate Jacobian-calibrated budget, with per-hand initial standard deviations `[.012,.040,.035,.035,.035,.035]` rad. PPO settings and entropy/noise annealing match Stage3.

| Weighted group | Maximum per control step | Signal |
| --- | --- | --- |
| Object hold | .055 | Broad pose relative to the settled reset pose, multiplied by actual clearance and unloading |
| Grasp | .060 | Genuine underside and palm loading plus current-box-frame palm-face approach |
| Stable support | .050 | Bilateral support, palm loading, clearance, unloading and low speed/spin |

Putting the box on the table eliminates object-hold and stable-support income. The grasp reward remains informative before palm contact. Time −.006, terminal success +40, failure/timeout −3, weak realized-velocity/legal-target costs, bounded thumb-clearance cost and collision costs match Stage3. There is no potential function, action-slew penalty, right overload penalty or changing reward recipe. Reward means and standard deviations are measured and logged, without claiming that fixed caps equalize actual variance.

## Complete success

Require **150 consecutive control samples** of the original strict palm-contact conditions: clearance >35 mm, table load <5% of weight, each hand's long-finger underside load >7% of weight, total >60%, at least one of four long fingers per hand, and each actual palm's side-wall load >1.5% of weight. No wrist/body support can qualify.

Pose tolerances remain broad: XY drift <120 mm, height change <100 mm from the reset goal, tilt <.35 rad and yaw change <.60 rad. Speed/spin must be below .08 m/s/.5 rad/s. Body/arm-table forces must be <2 N and combined hand-table force <3 N. Failure and the eight-second episode limit match Stage3.

## Validation scope

The constant-motor-target feasibility check retained genuine bilateral underside support for three seconds on **32/32 qualified DR starts**, with no box state or force writes after reset. **Full palm-grip successes were 0/32**; this is not a complete holding-policy success result. Partial reset, finite data and neural critic storage checks passed. See the separate [validation](../../../reports/SideMoveStage4Probe-validation.json) and [training startup](../../../reports/SideMoveStage4Probe-startup.json) receipts.

Both real palms remain required by the policy success gate. Fresh deterministic evaluation settles and qualifies independent DR candidates, reports all rejections and uses the first episode only. The generated initial distribution remains a material limit when interpreting policy results.

## Archived trained policy

The accepted **U400 / 52,428,800-sample** policy is archived at [`artifacts/SideMove/Stage4Probe/policy.pt`](../../../artifacts/SideMove/Stage4Probe/policy.pt). This evaluation artifact contains actor/critic weights and metadata, without optimizer state or private paths. Training stopped and was preserved at **U415 / 54,394,880 samples**.

The selected checkpoint passed **2,048/2,048** fresh-DR first episodes at seed 20361112. A second independent seed, **20371112**, again passed **2,048/2,048**, with zero rejected initial states and zero failures. Each result requires the complete **3-second real-palm and long-finger contact gate**; the Wilson 95% lower bound is **99.8128%** per test. These are learned-policy results, separate from the earlier underside-only feasibility controller check. The [archive receipt](../../../reports/SideMoveStage4Probe-archive.json) records source/model hashes, evaluations and the final training counter.

```bash
python scripts/side_move/stage4_probe.py evaluate --headless \
  --num-envs 2048 --checkpoint artifacts/SideMove/Stage4Probe/policy.pt \
  --seed 20371112 --output outputs/sidemove/stage4/archived-evaluation
```

This result applies to the generated airborne reset family. It does not establish a successful Stage3-policy handoff.
