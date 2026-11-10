# SideMove / Stage3 Probe

**V2 is stopped and preserved as an auxiliary experiment. Its reset family is not compatible with the actual Stage2 policy handoff.** The [handoff audit](HANDOFF_AUDIT.md) withdraws the earlier compatibility claim and quantifies the displacement and precompleted grasp. No accepted Stage3 handoff policy is available yet.

The historical **`s3-v2`** recipe trains a bilateral lift with **both real palms loaded against the side walls** and long fingers supporting the underside. It requires an actual height increase of at least **65 mm**, whole-box clearance above **35 mm**, and a fixed **0.5-second** complete-contact dwell. Sustained holding remains the separate archived [Stage4 Probe](../Stage4Probe/README.md).

The [historical V1 recipe](V1.md) learned lifting but stalled at right-palm acquisition. Its [diagnosis](DIAGNOSIS.md) identified a near-limit wrist posture, a broad approach proxy and unconstrained forward drift. V1 stopped and was preserved at U711 / 93,192,192 samples. V2 has an independent reset bank, source directory, seed and random actor/critic initialization.

## Reproduce

Use the configured Isaac Lab Python interpreter from the repository root. Build the bank only after strict validation succeeds; its source hashes must match training.

```bash
python scripts/side_move/stage3_probe_v2.py validate --headless \
  --num-envs 32 --seed 20261113 \
  --output outputs/sidemove/stage3-v2/validation

python scripts/side_move/stage3_probe_v2.py check --headless \
  --num-envs 32 --seed 20261113 \
  --output outputs/sidemove/stage3-v2/check

python scripts/side_move/stage3_probe_v2.py build-bank --headless \
  --num-envs 512 --bank-size 8192 --seed 20261113 \
  --output outputs/sidemove/stage3-v2/bank

# Fresh random actor/critic and empty optimizers; no --checkpoint.
python scripts/side_move/stage3_probe_v2.py train --headless \
  --num-envs 2048 --bank outputs/sidemove/stage3-v2/bank/stage3-bank.pt \
  --arm-noise-mm 12 --episode-seconds 8 \
  --horizon 64 --minibatch 8192 --epochs 5 --updates 3000 \
  --save-every 25 --eval-every 50 --seed 20261113 \
  --output outputs/sidemove/stage3-v2/train

python scripts/side_move/stage3_probe_v2.py evaluate --headless \
  --num-envs 2048 --checkpoint outputs/sidemove/stage3-v2/train/best.pt \
  --seed 20361113 --output outputs/sidemove/stage3-v2/evaluation
```

The experiment ran on the RTX 4070 Ti SUPER and stopped at U100 / 13,107,200 samples. The commands above reproduce the auxiliary V2 task, not a valid Stage2 handoff. Source and fresh-start receipts distinguish it from V1. A V1 bank or checkpoint cannot be used to resume this recipe.

## Generated low initial grasps

`configs/SideMoveStage3SeedsV2.json` contains natively settled, generated table-edge grasps. They retarget the static geometry of an accepted Stage4 grasp into a low, tilted Stage2-compatible scene, using arm IK branches with joint margin. Right long-finger targets are 0.08 rad more curled than the source grasp, so genuine right underside loading survives lifting. The current bank expands **fixture 0**, source candidate 25.

The active initial box COM is approximately 50 mm beyond the table edge, tilt .125 rad, left underside gap 35 mm, and whole-box clearance about **−45 mm**. The table and box placement put the grasp within a comfortable robot workspace. Actual loaded joint positions, follower deflections and motor targets are stored separately. All four long fingers can carry load, but success requires only one or more per hand.

**Both palm contacts are already present in this generated reset family.** This probe trains lifting while retaining and correcting the grasp. It does not establish palm acquisition from the archived Stage2-policy endpoint distribution or an end-to-end Stage2 handoff. The height-gain and clearance requirements prevent a reset posture from counting as a completed lift. No Stage4 policy weights, controller actions, imitation loss or preceding checkpoint enter PPO; the ready posture initializes only the absolute-action output bias.

DR uses common XYZ placement ±5/5/2 mm, hand target jitter ±4 mrad, .9–1.1 kg mass, .30–.44 box friction, .95–1.05 PD gain multipliers, and .32–.38/.27–.33 table static/dynamic friction. Each candidate settles for 150 native physics steps. Initial qualification requires low pose, genuine bilateral underside loading and palm contact, low speed/spin, and no meaningful body/table support. The recorded bank accepts **8,192 of 8,193** candidates; the rejected candidate is excluded.

## Fixed reward and control

| Weighted group | Maximum per control step | Definition |
| --- | --- | --- |
| Object lift | .040 | Direct clearance peak at 90 mm; broad orientation/pose agreement; smooth gates for the weaker palm and weaker underside support |
| Grasp | .060 | Balanced real palm loading, underside support, actual palm-surface approach and palm-normal alignment |
| Stable support | .040 | Both palms, bilateral underside loading, clearance, unloading and low speed/spin |

The palm guide uses the native surface near local Y = −20 mm and a **10 mm approach scale**, replacing V1's 45 mm scale. Palm normals align to the **current box side walls**. Fore-aft drift begins losing object-pose income beyond 20 mm, with a 45 mm decay scale. A small wrist-margin cost, capped at .003, discourages near-limit wrist postures. Object income drops smoothly if either palm or underside support disappears, keeping useful gradients before full contact while reducing rewards for incomplete lifts.

Time −.006, terminal success +40 and failure/timeout −3 remain. Excessive realized velocity costs at most .001; there is no action-slew penalty, potential function, right-hand underside overload penalty, reward curriculum or policy switching. Group means and standard deviations are logged; reward weights remain fixed throughout training.

Actor and critic are separate **512/256/128 ELU MLPs**, both receiving **163 observations** with `[0,0,1,0]` at the end. New inputs expose palm-normal alignment, wrist margin, height gain and fore-aft drift. All 26 actions remain absolute joint positions relative to model zero: `q_target = clamp(action * scale, joint_limits)`. Physics/control run at 300/50 Hz.

Arm exploration has a **12 mm** aggregate Jacobian/finger-lever budget. Initial per-hand standard deviations are `[.015,.040,.035,.035,.035,.035]` rad. PPO retains actor/critic learning rates 5e-5/3e-4, gamma .995, GAE lambda .95, clip .2, five epochs, KL limit .025 and PopArt. Entropy falls from .001 to zero over 500 updates; noise upper bounds fall from 2× to 1.2× over 1,500 updates. There is no teacher or IK inside the policy step.

## Complete physical success

Require **25 consecutive control samples** satisfying all conditions:

- Each real base palm's side-wall normal load exceeds **5% of box weight**; proximity, thumbs and wrist adapters cannot substitute.
- Each hand carries more than **7% of weight** through at least one of its four long fingers, with combined underside load above **60% of weight**.
- Box rises at least **65 mm** from its qualified reset pose, whole-box clearance exceeds **35 mm**, and table load is below **5% of weight**.
- Broad final pose: XY drift below 220 mm, height error below 150 mm around reset height +100 mm, tilt below .35 rad, yaw change below .60 rad.
- Speed/spin below .12 m/s/.7 rad/s, body and arm-table force below 2 N, combined hand-table force below 3 N.

## Qualification and training status

Both the local RTX 5060 Ti and remote RTX 4070 Ti SUPER pass **32/32 complete native lift checks** under DR, including both real palms and underside support for the full dwell. The validation controller only commands robot joints; box state/velocity/force writes are trapped after reset. Its actions are never PPO training data. Finite observations/rewards, isolated partial reset and neural critic storage checks pass; all **53 repository tests pass**.

The [V2 validation receipt](../../../reports/SideMoveStage3ProbeV2-validation.json) records both machines, the bank rejection count and measured forces over successful dwell windows. The [startup receipt](../../../reports/SideMoveStage3ProbeV2-startup.json) records random weights, empty optimizers and observed training contacts. These physical checks and startup force statistics do not constitute a final learned-policy success rate; periodic fresh-DR evaluation measures that separately.

The first scheduled U50 fresh-DR evaluation has **0/2,048 complete successes**, zero failures and zero airborne episodes. The physical qualification above remains a controller result on the substituted initial distribution. V2 is stopped; strong initial palm contact must not be interpreted as learned handoff acquisition.
