# Whole-hand contact training and gated SideMove integration

**Archived hand results:** [2026-12-01 下午阶段成果（中文）](RESULTS.zh-CN.md)
includes the actual update-1050 checkpoint, video, physics trace and server
evaluations through update 1100. It supersedes the early progress snapshot below
for assessing hand results. This document preserves the original experiment plan.

The requested behavior is bilateral four-finger underside support, with each
thumb naturally unfolded and its distal surface contacting the box side. Once
the whole hand is stable, transfer that behavior into the GPU6 four-stage
SideMove task and train the combined policy.

This experiment is isolated from the existing GPU5/GPU6 jobs. Code is published
only in `Levi-0805/DexLab-AR5-SideMove`, branch
`train/wholehand-merged-20261201`. The previous four-finger trainer and physics
implementation have not been edited.

## Launch-time status snapshot (2026-12-01 10:58, Asia/Shanghai)

The supervisor launched on **GPU1 at 10:51:41**, with **512 environments** and a
first warmup budget of **1500 PPO updates**. Actual PPO updates are running.
The full-task merged training has **not** started: the hand gate has not passed.
At the 10:58 snapshot, warmup had reached update 15. At update 2, deterministic
Lift→Hold success was **137/512 (26.76%)**, versus **59/512 (11.52%)** at the
zero-residual baseline. This early comparison is a development observation,
not an independent generalization result or a convergence claim.

The update-2 actual box-speed maximum was **0.2322 m/s**, above the release
threshold. Post-reset settling and subsequent motion are measured separately;
the high maximum remains after settling, so it cannot be dismissed as only an
initialization artifact. The policy still needs to improve.

Server paths:

```text
/home/shizhanxu/sidemove-wholehand-merged-20261201/Ultra
/home/shizhanxu/sidemove-wholehand-merged-20261201/outputs/pipeline.json
/home/shizhanxu/sidemove-wholehand-merged-20261201/outputs/warmup/status.json
/home/shizhanxu/sidemove-wholehand-merged-20261201/outputs/merged/status.json
```

The last path will exist only after the hand gate passes and integration starts.
The supervisor writes a failure record and stops after three failed launches;
it does not report a failed launch as successful training.

## Contact contract

- All four long fingers on **each** hand must provide underside support.
  Each contributes over 1% of box weight; no finger supplies 55% or more of its
  hand's load; each hand supplies over 7% of box weight.
- Only contact from the two distal thumb bodies, with a normal force into the
  correct box side, counts as thumb support. Palm, thumb-base housing, bottom
  contact and tangential friction do not substitute for this test.
- Both distal thumbs must provide over 2% and under 150% of box weight in side
  normal force. The broad upper bound is a rejection limit, not a target force;
  the reward saturates at 8% and penalizes excessive force above box weight.
- Measured thumb J0 must be between 0.15 and 1.25 rad; J1 between 0 and 0.65 rad.
  These limits avoid the previous nearly fully curled J1 pose. Joint-angle
  compliance alone is insufficient: actual distal side contact is required.
- Lift must gain over 4.5 cm and sustain whole-hand stability for 25 control
  ticks. Hold needs a 150-tick window, with 95% stable samples and box speed
  below 0.04 m/s. Contact/clearance/tilt checks remain active.

The native lab model uses implicit PD at 200 Hz and policy control at 50 Hz.
Arm-only gravity compensation and existing hand/flange physics are preserved.
No hand dynamics identification or measured real-world friction compensation
is claimed here.

## Measured thumb search and input provenance

`probe_thumb_side.py` tested 64 symmetric thumb targets across two measured
four-finger grasp states (128 native simulation lanes). It gradually unfolded
the thumbs, then lifted 6 cm and held. Three lanes met the final hold criterion.
Two selected lanes, 84/85, used J0=0.892857 rad (51.16°) and
J1=0.235714 rad (13.51°). Their final hold samples had both four-finger support
and distal thumb side contact. Lane 84 mean thumb side loads were approximately
1.51 N / 0.93 N; actual lift was 5.96 cm.

The warmup seeds are measured **post-unfold, pre-lift states** from these lanes,
not artificially positioned boxes. They retain their measured velocity and
servo state. They are two grasps from **one source box pose**, not a workspace
dataset or static equilibrium proof. An initial attempt to use final lifted
states was rejected because the next 6 cm IK lift exceeded the 3 mm reachability
tolerance. The tolerance was not relaxed.

Fixed continuous sweep success did not survive all resets and stochastic
actions. A local 32-environment, two-update check reached 29/32 deterministic
Lift→Hold successes but 0/32 stochastic successes. It also exceeded the speed
limit. These failures are why the production gate remains mandatory; the
larger server result is the current training evidence.

Input files: `artifacts/wholehand_20261201/config.json`, `seeds.pt`.
The prepared hand teacher starts from GPU2 update-1500 hidden actor features,
with zeroed residual output heads, fresh critics and optimizers, and new
whole-hand contact objectives. It is not an exact resume of the old objective.

Required external checkpoint checksums:

| Artifact | SHA-256 |
| --- | --- |
| GPU2 update 1500 | `f2405c5749b24a434ad70b6c92ada1bba449c8e9a7346aed195077389c778f93` |
| Frozen GPU6 update 5800 | `aca049c4fce3e8393b717d1a94aad0aa7658c17162ccca30ca3396bfddbf60cb` |

The large checkpoint files are not included in this source commit. They are
present in the isolated server experiment. Every generated manifest records
the actual source, model, seed and checkpoint checksums.

## Warmup gate and full-task integration

Warmup uses a native IK reference (6 cm over 3 s) plus bounded learned residuals.
The four long fingers on each hand use two coordinated command axes. Thumb,
finger and arm target changes have velocity and acceleration limits. The first
0.5 s after a physical reset is explicitly marked as settling; it is not counted
as lift gain, but settling failures and total peak speed are still reported.

Evaluation runs at update 2, then every 50 updates, using deterministic actions
and stochastic policy actions. **Both** must exceed 90% Lift→Hold success, have
post-settling speed below 0.12 m/s, zero settling failures and zero attempts to
write box state during actions. Only then is `hand-ready.json` written.
Evaluation covers these narrow seeds; it is not an independent pose holdout.
Every 500 updates a brief records the result and flags stalled progress. If no
hand gate is achieved by 1500, the supervisor reports `hand_gate_not_passed`
and leaves full-task integration unstarted for diagnosis.

The hand policy has 192 observations and 22 residual actions; the GPU6 parent
has 165 observations and 26 absolute joint commands. Their weights cannot be
directly concatenated. Integration therefore:

1. Re-executes the qualified whole-hand teacher in native physics and checks
   that success remains above 90% before collecting its executed hand targets.
2. Loads the frozen GPU6 update-5800 policy as the full-task parent. Initializes
   only Lift/Hold hand output rows from measured teacher targets. At transfer,
   arm outputs and Push/Insert outputs are checked for exact preservation.
3. Adds coordinated four-finger commands, natural thumb bounds and real contact
   rewards to the full task. Lift/Hold success requires the new whole-hand
   predicates as well as the original geometric gates. This does not imply
   that all downstream arm motion remains unchanged after joint PPO training.
4. Preserves the parent's level-6 workspace curriculum and 40% push curriculum;
   30% of Lift/Hold resets additionally use measured hand seeds. Evaluations
   execute continuous stages, with no intermediate box-state substitution.
5. Performs two integration updates, requiring accepted Actor and Critic steps
   in **all four stages**, then resumes to a first combined budget of 1500.
   Every 100 updates evaluates the current domain from home and the old domain.
   Expansion requires both success rates above 90% and available domain coverage.

The combined trainer writes a brief every 500 updates. After 500 updates without
a new full-chain best, it changes stage sampling and bounded learning-rate caps;
it does not relax contact success criteria. This is an experiment, not proof that
transfer will immediately preserve the parent's prior success rate.

## Verification and remaining acceptance work

32 targeted tests passed (contact attribution, single-finger rejection,
thumb-angle/contact requirements, arm-output preservation, existing synergy,
holding and joint logic). A native 32-environment integration smoke produced
64 samples and an accepted Actor and Critic update in each of the four stages.
It checked finite observations, critic storage, physical/servo continuity and
controller-state restoration, with zero box-write attempts. See the accompanying
`merged-interface-smoke-protected.json` for the actual update statistics.

That smoke uses measured seed targets to exercise interfaces. It is **not** a
qualified teacher, full-chain evaluation or production merge release. An earlier
unprotected interface smoke had Lift/Hold Actor rollbacks; the production-matched
protected check and release assertion now require actual accepted Actor steps.

Remaining work: pass the hand gate, learn acquisition and continuous four-stage
execution with the new hand behavior, verify broad-domain/old-domain success,
and review rendered closeups for thumb/finger geometry. Detailed hand self-contact
and real-hardware behavior have not been independently validated. A good narrow
hand pose cannot yet be presented as a broadly successful merged model.
