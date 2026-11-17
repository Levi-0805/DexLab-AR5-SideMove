# SideMove: shared versus per-skill world models

This is an experimental ablation, not a demonstrated replacement for PPO's
time to native success. R3 stopped normally at update 1800. Its checkpoints and
source remain in the separate `sidemove-super-20261117-r3` experiment.
The U200 pilot is followed by [long three-configuration training on two GPUs](../../../../reports/SideMoveWorldModels-Long/README.md).

## Research basis

- [Schiewer & Wiskott, 2021](https://arxiv.org/abs/2111.08010) observe task
  confusion in shared latent dynamics and improve performance with isolated
  task subnetworks at the same parameter budget. Their gridworld/VizDoom tasks
  are evidence that interference is possible, not evidence that AR5 sharing is
  the cause of our failure.
- [SuperMimic, CoRL 2026, v2](https://arxiv.org/abs/2610.28480v2) exploits common
  humanoid dynamics across reference motions. It fits autoregressive replay
  windows and freezes the model during short BPTT policy updates. Its downstream
  interfaces reuse dynamics while defining their own rewards and critics.
  [Official code](https://github.com/HybridRobotics/supermimic) computes tracking
  rewards from predicted states. Our learned dense reward/contact heads introduce
  another source of gradient error; separating models does not remove it.
- [PWM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/240ea1741b205ea295721d55184ac43b-Abstract-Conference.html)
  pretrains task-conditioned latent dynamics, then extracts policies through
  first-order gradients. Its contact/chaos experiments emphasize regularization,
  smoothness and useful gradients, rather than prediction accuracy alone.
- [Mixture-of-World Models, 2026](https://arxiv.org/abs/2602.01270) combines a
  shared backbone and task-conditioned experts with gradient-based clustering.
  This is a possible later middle ground. It is not the implementation tested
  here and is not direct BPTT evidence for this manipulation task.
- [TD-MPC2, ICLR 2024](https://arxiv.org/abs/2310.16828) demonstrates one agent
  across 80 tasks and multiple embodiments/action spaces. It is relevant shared
  world-model evidence; its planning/trajectory optimization is different from
  this BPTT policy update.
- [Suh et al., ICML 2022](https://proceedings.mlr.press/v162/suh22b.html)
  analyze how stiffness and discontinuities undermine first-order gradient
  estimates through bias and variance. This motivates checking native return
  changes rather than relying on a finite gradient norm.
- [AHAC, 2024](https://arxiv.org/abs/2405.17784) adapts the differentiation
  horizon around stiff contact dynamics. Our ablation keeps the horizon fixed
  at eight for both conditions; adaptive horizons are not part of these results.
- The user-specified
  [manipulation adaptation](https://github.com/emoPointer/supermimic_manipulation)
  remains a separate implementation reference, not the official humanoid code.

The official SuperMimic source was inspected at
[`7e94b073`](https://github.com/HybridRobotics/supermimic/tree/7e94b073940b7a19b9a82ff01e191cfb35c4ba91).

AR5 has identical physical rules in every stage but different contact regimes,
reset distributions, dense rewards and termination rules. Independent models can
reduce statistical interference; they also discard useful physics transfer.
Exploration is controlled by the real collector. Four models by themselves do
not supply missing successful states or independent uncertainty estimates.

## Implementation

`wm_scope=per_stage` routes by the known native stage. Each of four members owns
its complete dynamics/reward/event network, input/output moments and Adam state.
Each sees only transitions beginning in its own skill. Native boundary rows are
retained; later rows in a replay window are masked. No model is applied through a
handoff. Actors/critics remain private as in R3, with the same compact inputs.

`wm_sampling=balanced` cycles through the four skills. `wm_batches=16` means
**16 batches total**, four per skill, in both shared and private arms. It does not
mean 16 per member. Validation/readiness is per skill in both arms; a bad model
does not pause unrelated actors. Parameters, normalizers and sampling ownership
are recorded explicitly. Complete checkpoint/optimizer restoration is tested.

## Fixed-data experiment

1. Freeze the R3 U1800 policy/critic bundle. Collect 256 control steps in 512
   worlds, with fixed paired skill slots and identical calibrated exploration.
   This yields 131,072 native transitions. No actor, critic or model is updated
   during collection. Record exact pre-boundary states, native rewards and events.
2. Training worlds reset only from the training seed bank. The last 103 worlds
   reset only from the native held-out bank. Entire worlds/episodes belong to one
   split. Only training worlds update normalization statistics.
3. Fit three conditions with seeds 17, 29 and 43, using the identical dataset,
   replay random streams, batch size 512, window 8, optimizer learning rate and
   1,024 **total** gradient batches:

   | Condition | Members | Widths per member | Total parameters |
   | --- | ---: | --- | ---: |
   | Shared, balanced | 1 | 1024/1024/1024 | 2,692,348 |
   | Private, full | 4 | 1024/1024/1024 | 10,769,392 |
   | Private, approximately matched | 4 | 448/448/448 | 2,735,344 |

   The last condition has 1.60% more parameters than shared. Full private has
   four times the parameters. Equal batches do not imply equal FLOPs across
   widths. Report measured wall time as well as per-skill physical/reward/event
   errors. Measure pairwise shared task-loss gradient cosines on fixed windows.

4. Freeze all fitted models. Test their gradients on the same native states and
   common policy/critic. Make parallel clones, restore once and warm five steps
   together. Probe constant action-bias coordinates, scaled by calibrated action
   standard deviations, using central differences at radii .25 and .125. Include
   duplicate zero-bias controls and random directions. Compare dense and full
   bootstrapped objectives separately. Check real returns after a small step in
   each model's suggested direction. Exclude/report boundary and clone mismatch
   cases. Retain the raw tensors; contact finite differences can be noisy and
   scale dependent. This is a local bias-gradient diagnostic, not a claim about
   the exact Adam actor update or long-horizon policy success.

The fixed-data study isolates model fitting from exploration changes. The
private/shared comparison changes both parameter and normalization ownership;
it does not, alone, isolate those two effects. The approximately matched arm
tests whether a benefit requires four times the capacity.

### Contact-cache control and revised native probe

The initial parallel-clone probe is retained as a diagnostic. After five common
warmup steps, Push/Receive clones differed by up to 10–18 mm and Lift by 2–6 mm,
despite restoring the same physical fixture. No boundaries caused these
exclusions. Those stages have **zero eligible states** under the predeclared
clone-match check, so their finite differences cannot establish gradient quality.
Floating point/contact-cache sensitivity across worlds is a plausible cause;
the clone data do not isolate which simulator mechanism causes the difference.

The replacement uses a **fresh simulator process per condition**, with identical
seed, world IDs, fixtures, warmup, and common policy/critic. Two zero-bias controls
match all 512 initial states and eight-step returns exactly. Evaluate each model's
positive and negative direction, plus two random-direction pairs, in separate
processes. Require initial physical/contact/reference/process-state agreement
before pairing a candidate with its control. Test 128 unique held-out starts per
skill. Report dense and bootstrapped native returns separately, with bootstrap
intervals over the paired starts. The suggested direction uses reward plus a
norm-budgeted bootstrap gradient, in local action-bias coordinates. It remains a
mechanistic diagnostic rather than the exact Actor-parameter Adam update.

## Online comparison

Use fresh random initialization and identical native task/bank, seed, compact
inputs, horizon, critic targets, noise, model batches, readiness/rollback rules
and evaluation fixtures. Run sequentially on the same 4070 without GPU contention.
`SideMoveJointSuperMimicTaskModels.json` and
`SideMoveJointSuperMimicSharedBalanced.json` differ only in `wm_scope`.

Report real transitions, elapsed time including evaluation, individual native
successes and full-chain success. Iteration speed and model RMSE alone are not
convergence. One paired online seed is a pilot; use more seeds before claiming
a reproducible policy-learning or wall-time advantage. R3's pooled sampler and
global readiness differ, so its old learning curve is historical context only.

After the 200-update online pilots, load each final compact policy into separate
fresh simulator processes, one for skill validation (2048 worlds, 512 starts per
skill) and one for uninterrupted chain validation (256 worlds). Load no world
model or optimizer. Hash the physical/process/context/reference inputs before
the first action and require equality across conditions within each validation
kind. This checks final policy success without inheriting different training
contact-cache histories. These fixtures are validation data used by the native
guard, so this is not a blind final test.

`audit_world_model_pilot.py` additionally checks initial policy/critic/moment
hashes, identical model initialization, empty optimizers, RNG and bank-generator
states, source fingerprints, and actual equal model/real-transition budgets.

## Reproduction tools

- `scripts/side_move/study_world_models.py collect --source <preserved-R3> ...`
- `scripts/side_move/study_world_models.py fit --source <new-source> --steps 1024 ...`
- `scripts/side_move/probe_world_model_gradients.py --source <new-source> --models ...`
- `scripts/side_move/fresh_world_model_directions.py run --source <new-source> ...`
- `scripts/side_move/fresh_world_model_directions.py summarize --source <new-source> ...`
- `scripts/side_move/audit_world_model_pilot.py --run-root <experiment>`
- `scripts/side_move/validate_world_model_policy.py --source <new-source> --kind skills ...`

Raw datasets/checkpoints remain on the server. Compact manifests, reports and
results are archived in `reports/SideMoveWorldModels-4070/`.
