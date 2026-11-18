# SideMove / Joint Training

The `super` branch adds [world-model analytic-gradient training](SuperMimic/README.md)
with stage-specific Actor inputs (85/85/87/89 dimensions) and native PhysX
validation. Use `configs/SideMoveJointSuperMimic.json` for that algorithm. The PPO
recipes and archived results below provide its baseline.

The [November 18 PPO and world-model experiment](../../../reports/SideMoveJointPPORepair/README.md) tracks curriculum training, compact-input controls and native Open/Insert gradient checks.

[PPO Ultra](PPOUltra/README.md) trains the four SideHold-v2 policies from scratch with the published Push curriculum and asynchronous held-out evaluation.

## Current deployment and frozen BBC

The current RTX 4090 deployment is [SideHold v2](SideHold-v2/README.md), with palm **or spatially verified thumb side contact** and a 3 s holding window requiring at least 95% valid samples and no contact gap longer than 100 ms. The historical strict-palm experiment below remains documented separately. A [fresh random-weight replication](SideHold-v2/RandomInitialization/README.md) runs independently on the RTX 4070 Ti SUPER.

The 4090 source was verified against all **60 deployed source fingerprints** on 2026-11-11. Its evaluated **U600** snapshot is archived as the Basic Behaviour Control (BBC) bundle at [`artifacts/SideMove/JointTraining/BBC-U600`](../../../artifacts/SideMove/JointTraining/BBC-U600). The receipt includes the complete deployed configuration, source and checkpoint hashes, calibrations, and evaluations. It contains four independent frozen policies, not a newly trained shared actor.

| U600 evaluation | Result |
| --- | ---: |
| Uninterrupted deterministic global-start chains | 255 / 256 |
| Deterministic held-out starts, stages 1 / 2 / 3 / 4 | 512 / 483 / 512 / 499 out of 512 each |
| Object-state write attempts during chain evaluation | 0 |
| Training physical-state restoration error after evaluation | 0 |

These are rule-scheduled BBC results; they are not results for the learned TSC. The exported bundle omits optimizer state and is intended for evaluation and frozen control. U500 had been evaluated successfully but rotated out of the running checkpoint retention before export; U600 is the actual archived snapshot. Existing training continues independently of this immutable export.

Reproduce the deployed joint training from random weights with:

```bash
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointSideHoldRandom.json --num-envs 4096 \
  --output outputs/sidemove/joint/sidehold-random
```

The separate `Hybrid` branch adds task-specific control over this BBC; see its root README for the algorithm and training command.

## Original strict-palm experiment

Train **Push/Receive → Open/Insert → Lift → Hold** in one vectorized native PhysX environment pool. This implementation adapts the user-owned [LHTB algorithm](https://github.com/jiamandu/LHTB/blob/main/docs/algorithm.md), pinned to `e698aed02980aa5e02ab99617c601c8c020332ea`, to the AR5/B06 robot and the validated SideMove probes.

Each stage owns an independent **Actor, Critic, Gaussian standard deviations, two Adam optimizers, observation statistics, PopArt state, learning-rate schedule and KL guard**. There are four Actor/Critic pairs and eight Adam instances, with no shared neural parameters. The joint bundle selects the policy using the stage one-hot; skill scheduling follows the physical success rules.

The requested training host is the **RTX 4070 Ti SUPER**, using **4,096 total environments shared across all stages**. The previous isolated Stage3 reproduction was stopped and preserved at U460 / 60,293,120 samples. Joint training starts with random networks and empty optimizers. Probe weights are used only to collect seed simulator states, never to initialize or supervise the joint learner.

## Reproduce

The repository includes the frozen seed/holdout bundle at [`assets/reset_banks/SideMoveJointLHTB-v1.pt`](../../../assets/reset_banks/SideMoveJointLHTB-v1.pt). Its SHA-256 is `9e88d72d5a8c9b95976c1a56e1d4f0a9c17ede87c036ab5532bcf09b7e67dc40`. Use the configured Isaac Lab Python interpreter from the repository root.

```bash
python scripts/side_move/joint.py check --headless \
  --config configs/SideMoveJointLHTB.json --num-envs 64 \
  --output outputs/sidemove/joint/check

# Fresh independent learners; no --checkpoint.
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointLHTB.json --num-envs 4096 \
  --output outputs/sidemove/joint/train

# Separate held-out skill and uninterrupted full-chain evaluation.
python scripts/side_move/joint.py evaluate --headless \
  --config configs/SideMoveJointLHTB.json --num-envs 2048 \
  --checkpoint outputs/sidemove/joint/train/latest.pt \
  --output outputs/sidemove/joint/evaluation
```

`--checkpoint` during training resumes a complete joint bundle only when recipe, source fingerprints and bank checksum agree. It restores all private optimizer/value/normalization states, reservoir contents, slot statistics and RNG state. An isolated probe checkpoint cannot resume this trainer.

## Initial banks and distribution shift

Each stored physical state has **144 values**: all 46 joint positions and velocities, 26 motor targets, box pose/velocity, table pose and six DR parameters. Quaternion order is wxyz; positions exclude environment origins. Native loaded follower deflections and measured velocities are retained. Captured endpoints are never relocated, retargeted or zeroed after capture.

| Skill start | Seed states | Generated probe starts | Actual predecessor terminals |
| --- | ---: | ---: | ---: |
| Stage1 | 8,192 | 8,192 validated global DR starts | 0 |
| Stage2 | 8,192 | 4,096 original Stage2 DR starts | 4,096 successful Stage1 R7 terminals |
| Stage3 | 8,192 | 0 | 8,192 certified Stage2 U200 terminals |
| Stage4 | 8,192 | 4,096 original airborne Stage4 DR starts | 4,096 successful Stage3 V1 terminals |

A separate **512-state holdout per stage** uses fresh global DR, unused generated-bank slots, and independently collected predecessor terminals. Stage2/4 holdouts keep both provenance groups. Every captured predecessor completed its full original success predicate and dwell, without object assistance. Collections stop when their bank target is filled, so capture count divided by candidate count is not an evaluation success rate.

Generated states provide an already validated bridge distribution; actual endpoints expose the physical handoff distribution. Sampling chooses these groups equally before weighting individual slots, preventing one family from monopolizing resets. Stage3 uses actual Stage2 terminal records rather than the old single-fixture V1 reset generator.

The [bank receipt](../../../assets/reset_banks/SideMoveJointLHTB-v1.json) records source policies, source-bank checksums, capture counts and provenance. Frozen bank collection used Stage1 U1400, Stage2 U200, Stage3 U500 and Stage4 U400. These policies are archived under `artifacts/SideMove/Stage<N>Probe`.

## LHTB reset and replacement rules

- Initially sample reset stages uniformly. After each stage has 200 completed episodes, use `p[k] = .1 + .6 * w[k] / sum(w)`, with `w[k] = 1 / (effective_success[k] + .1)`. Effective success also considers the real-handoff cohort when enough results exist.
- Within a provenance group, sample slots with a 20% uniform component and 80% inverse-success weighting. Duplicate slot outcomes are aggregated before EMA updates.
- Successful learned predecessors populate a separate 8,192-slot successor ring. The immutable seed banks remain available.
- Online-state mixing requires at least 32 downstream wins, downstream success above 20%, and at least 64 real-handoff outcomes with success above 20% when that cohort exists. It ramps gradually with incoming terminal count and competence, capped at 80%.
- Ring slots carry generation tickets. A delayed episode outcome cannot update difficulty statistics for a different state that replaced its original slot.

These are reset-distribution updates, not changes to the reward recipe. Generated-cohort success cannot by itself unlock wholesale replacement with online handoffs.

## Physical scheduling and success

A successful Stage1/2/3 changes only the stage label and its references/history. **The robot, motor targets, box, table, velocities and DR remain physically unchanged**, with no settling step, restore or IK during a handoff. A skill boundary cuts GAE, so one Critic cannot bootstrap from its successor's value function. Failure/timeout resets from the adaptive bank; Stage4 success completes the current chain and resets.

The success conditions remain those of the selected probes:

- **Stage1 R7:** left pushing and right receiving history, stable over-edge COM, actual right underside support, and 0.3 s dwell.
- **Stage2:** right lowering and natural-opening history followed by genuine bilateral long-finger underside support, table pivot contact, and 0.3 s dwell.
- **Stage3 V1 side support:** actual lift and unloading, long-finger underside support, palm **or thumb** side-wall contact on each hand, and 0.5 s dwell.
- **Stage4 original holding:** **both actual base palms** against the side walls, bilateral long-finger underside support, airborne pose/velocity/contact limits, and **3 uninterrupted seconds**. Thumb support does not replace either palm here.

All contact points and relative hand targets use the current box frame. Native joint-limit excursions above 0.15 rad terminate an invalid rollout in addition to the original drop/tilt/speed/finiteness checks. No controller, residual action or object assistance enters PPO.

Only a scene that starts from Stage1 and completes all four stages without reset counts as a full training chain. Stage4 success from a holding-bank reset is a skill result, not a full-chain result.

## Robot-specific PPO

Both networks in every private pair use **ELU `[512,256,128]`**, **165 observations** including the complete four-stage one-hot, and 26 raw Gaussian absolute joint targets. Action mapping is `q_target = clamp(action * stage_scale, native_limits)`, relative to robot zero. Physics/control run at **300/50 Hz**.

The original probe action calibrations are preserved. Arm exploration budgets are **30/15/20/8 mm** by stage, using the native Jacobian and 135 mm finger lever. Stage1 retains its near-edge exploration fade. Per-stage entropy/noise annealing is measured in **131,072 samples for that policy**, avoiding four-times-faster annealing merely because four learners share the pool.

PPO uses Actor/Critic learning rates 5e-5/3e-4, gamma .995, lambda .95, clip .2, KL target .025, five epochs and minibatches up to 8,192. Advantages, positive reward RMS scaling and PopArt are separate by stage. Observation statistics are fitted separately at initialization and then frozen; this prevents a normalization update bypassing the KL control on narrow joint noise. Tentative Actor updates exceeding twice the KL target roll back both weights and Adam moments and retry with a lower private learning rate. Other policies and Critics continue normally.

Original probe dense rewards and +40/−3 terminal outcomes remain fixed. No reward curriculum, BC, distillation, policy-weight warm start, learned router or reference-action loss is used. Weighted reward means and variances, each policy's sample/update counts, learning rate, KL and rollback count are logged separately.

## Evaluation and verification

Every 100 updates, deterministic evaluation scores distinct held-out starts, reporting generated and actual-handoff cohorts separately. Every 500 updates also runs uninterrupted full chains from global starts. Evaluation preserves/restores the training physical state, histories and RNG; it does not update reset or learner statistics. Best-checkpoint selection prioritizes the weakest real-handoff cohort, then the weakest whole skill and aggregate skill success.

The [verification receipt](../../../reports/SideMoveJointLHTB-verification.json) separates:

- Original probe observation compatibility: **zero measured difference**, with Stage2/3/4 each passing 64/64 standalone checks in the joint scene.
- Frozen-probe chain baseline: Stage1 127/128; Stage2 0/127 after direct physical handoff; **zero complete chains**. This measures the distribution gap the new learners must address.
- Native 4,096-environment state-preserving handoffs, isolated partial resets, critic-storage auditing and exact standalone-policy reload checks.
- Six actual local PPO updates / 1,572,864 transitions, approximately 25 seconds per update, with the corrected independent KL guard.
- Separate held-out/full-chain evaluation and zero measured training-state restore error in the 64-environment check.
- **83 CPU tests**, including optimizer/norm/KL isolation, Adam rollback, terminal GAE, difficulty sampling, immutable seeds, generation tickets and real-handoff checkpoint ranking.

These checks establish an executable learner, not a trained full-chain success rate. The [4070 startup receipt](../../../reports/SideMoveJointLHTB-startup.json) records the formal random initialization, host checks and first updates. Per-skill reset-bank success and full-chain success remain separate metrics.

## Rebuild the banks

The frozen bundle is sufficient for training. To recollect it, build the original Stage1 global, Stage2 generated and Stage4 generated banks into the input paths in the JSON configuration; collect actual Stage2 endpoints with `build_stage3_handoff_bank.py` for both training and independent holdout seeds. Then run:

```bash
python scripts/side_move/joint.py build-banks --headless \
  --config configs/SideMoveJointLHTB.json --num-envs 1024 \
  --output outputs/sidemove/joint/rebuilt-banks
```

This captures actual Stage1 and Stage3 terminals and constructs the mixed banks. A recollected file has its own checksum; update `bank_path` to that file before starting a new random run. `probe-check` compares native observations with the original probe implementations, and `probe-chain` evaluates the frozen probes without resetting between skills.

## Stage4 retention follow-up

The isolated [SideHold v2 experiment](SideHold-v2/README.md) addresses evolving Stage3 terminal states, palm-or-thumb holding, brief contact chatter, and matched noisy/mean-action evaluation. It forks Stage1–3 and initializes Stage4 anew; it does not modify the running original 4070 experiment.
