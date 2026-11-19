# SideMove Joint Training with analytic world-model gradients

The contact-replay experiment adds native action-direction tests and a four-stage training entry point. [Contact BPTT recipe and matched evaluation](CONTACT_BPTT.md)

## Four-actor BPTT on the RTX 4090

```bash
python scripts/side_move/joint.py train --task wm-bptt --headless \
  --output outputs/sidemove/wm-bptt
```

Four separately initialized actors receive only gradients of short imagined returns. The shared world model fits stage-balanced native transitions. The four value functions learn from native deterministic trajectories. Push and Open backpropagate through 16 control steps, Lift and Hold through eight. Each actor receives its stage-specific observation of 85, 85, 87 or 89 values.

For Push and Open the imagined dense return calls the native task reward on predicted joints, contacts and object motion. Arm kinematics recovers palm poses and speeds. Open carries the physical opening latch between model steps and uses a nine-coefficient estimate of the missing left upward force calibrated on training worlds. Lift and Hold use supervised reward heads. Skill completion and full-chain scores come from native deterministic physics.

Forty percent of sampled Push training resets use the published PPO Ultra **physical state bank**. This bank and the force calibration used historical PPO-generated data. The new actors, critics and dynamics start from fresh weights. Half the training worlds execute deterministic policies and the exploratory half applies stage-specific Gaussian control noise, correlated across time for Push and Open. Both supply imagination starts. The full configuration is [SideMoveJointWMBPTT.json](../../../../configs/SideMoveJointWMBPTT.json).

Each update collects 131,072 native transitions at 4,096 environments. Compare elapsed time and real samples to original-fixture success. The historical PPO U200 Open and U1500 Push checkpoints correspond to U400 and U3000 in this recipe. `status.json` records cumulative accepted actor steps, zero PPO updates and `native_counts[stage][source]`. Source zero is regular or handoff, source one is a Push curriculum start. The five counts are transitions, finished episodes, successes, native success-gate frames and frames with the Open latch set. The first held-out skill evaluation runs at U16, then every 100 updates. Chain scoring uses 256 original starts.

[Native Push/Open failure analysis](../../../../reports/SideMoveWMBPTT/README.md) · [Earlier PPO Ultra with Push-only BPTT](PPO_ULTRA_BPTT.md)

## Earlier shared and private models

The `super` branch supports shared and per-skill differentiable world models.
`SideMoveJointSuperMimicTaskModels.json` gives each of the four skills its own
complete model, normalizers and optimizer; `SideMoveJointSuperMimicSharedBalanced.json`
is the shared-model control with the same total fitting budget. See the
[research and controlled experiment protocol](WORLD_MODEL_STUDY.md).
`SideMoveJointSuperMimic.json` retains the pooled shared-model recipe. Native
PhysX remains the source of training transitions and every reported task success.
The existing PPO configuration remains available as the comparison experiment.

V4 checkpoints record model ownership and use a new schema. Audit/evaluate R3
checkpoints with their preserved R3 source; they are not a fresh V4 initialization.

```bash
python scripts/side_move/joint.py check --headless \
  --config configs/SideMoveJointSuperMimic.json --num-envs 128 \
  --output outputs/sidemove/super/check

# Random neural weights, empty optimizers and online reset reservoirs.
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointSuperMimic.json --num-envs 4096 \
  --output outputs/sidemove/super/train

python scripts/side_move/joint.py evaluate --headless \
  --config configs/SideMoveJointSuperMimic.json --num-envs 2048 \
  --checkpoint outputs/sidemove/super/train/best.pt \
  --output outputs/sidemove/super/evaluation
```

Use the machine's Isaac Lab interpreter and its existing library-path/EULA setup.
Training resumes with `--checkpoint .../latest.pt`. Source/config/bank mismatches
reject training resumes. Resume restores model, optimizers, normalization, counters,
bank and RNG; replay is refilled before updates. It is not a bitwise continuation
of the simulator. The default run stops after 4,000 iterations or six hours and
retains `initial.pt`, `latest.pt`, `best.pt` and two periodic snapshots.

## Algorithm and references

This is a task adaptation of the loop in
[SuperMimic, equations 1–3](https://arxiv.org/abs/2610.28480v2), informed by
[`emoPointer/supermimic_manipulation`](https://github.com/emoPointer/supermimic_manipulation).
It does not reproduce the humanoid paper's experiments or promise its H100 speedups.

Each iteration collects eight native control steps, fits 16 minibatches of
eight-step autoregressive replay windows (up to 64 when validation needs more fitting), then optimizes each Actor through
8 imagined steps. Model and target-Critic parameters are frozen inside the Actor
objective while **input derivatives remain connected**. The objective is the
discounted reward plus the surviving EMA target-Critic value. Critics regress to
32-step TD(lambda) targets from **native deterministic-policy trajectories**.
This native-value grounding is an intentional adaptation of the paper's imagined
Critic targets, introduced after the R2 degeneration audit. There are no
PPO ratios, log-probability gradients, imitation targets or transferred policies.

The model predicts joint/object increments, SO(3) rotation increments and contact
measurements. A learned head predicts the native dense reward after subtracting
terminal income and command-limit cost. Those two terms are reconstructed
analytically. Learned event heads predict native skill gates, failure, hard/soft
holding predicates and natural opening. Clocks, historical flags, dwell, timeouts
and the full 150-sample holding window advance analytically with hard forward
gates and straight-through sigmoid derivatives. This differs from the manipulation
reference's analytic geometric reward adapter: PhysX contact-derived rewards are
learned here, as permitted by the original paper's learned-head formulation.

Each model covers the full 46-DOF physical state, including mimic deflections and
velocities. Its inputs include executed, clipped 26-joint motor commands, the
table pose and all six actual randomization parameters. Transitions are captured
**before handoffs and automatic resets**. Replay windows include the terminating
transition and mask subsequent rows. Five percent of scene indices are held out
from fitting and normalization for model validation. Actors remain frozen during
the initial 64 iterations and whenever their own skill's validation error exceeds configured limits, including 15 mm
open-loop object-position RMSE. Critics learn from native data during warmup too.
Real successes, evaluation starts and real-handoff bank promotion rules are unchanged.

Actor and Critic MLPs retain separate parameters and optimizers per skill. Actors
use ELU 512/256/128, Critics 256/128; the world model uses SiLU/LayerNorm 1024/1024/1024.
FP32 integration/statistics and final Actor projection preserve small absolute
joint commands; optional BF16 is confined to MLP operations. Actor step acceptance
bounds the change on clean replay starts in units of calibrated exploration deviations;
rejected steps restore weights and Adam moments and reduce that Actor's rate.

Half the worlds collect deterministic mean-policy transitions; alternating worlds
collect noisy transitions at per-stage multipliers 1/.5/.25/.5 of the existing
calibration and contact-dependent factor. Both cohorts train the world model.
Only clean worlds train values and seed Actor rollouts; both cohorts appear in
the world-model validation split. Native returns, all three-second holding rules,
real contacts, reset reservoirs and stage handoffs remain unchanged.

The learned dense reward is restricted to the native envelope [-.1,.2] before
adding analytic command costs and terminal outcomes. With gamma=.995 and a
single +40 skill terminal, return cannot exceed 40.2. Value heads enforce this
upper bound, retain unbounded negative values, use EMA targets (tau=.02), and
fit native TD(lambda) with Huber loss. Actor optimization logs reward and terminal
value separately and limits bootstrap gradient norm to the reward-gradient
budget (floor .001). This prevents a frozen Critic's input derivative from
swamping task reward gradients. The Actor remains trained by BPTT through the
world model, without PPO or behavior cloning.

At each native validation, a skill that had at least 25% success and drops by
more than ten percentage points is restored to its best validated private
Actor/Critic/EMA/optimizer state. Its learning rate is halved. Other learners,
physics and reservoirs continue unchanged. Restored policies are evaluated again;
raw and recovered reports are stored separately. The validation pool is used for
model selection/rollback, so these scores are validation evidence, not a blind
final test.

## Input cleanup

PPO previously passed the same 165 columns, including a constant four-stage
one-hot, to each private Actor. The new routing label is separate from all neural
Actor inputs. The internal observation union has 93 columns, with explicit
per-stage selection:

| Actor | Inputs | Process/reference columns beyond the common 83 |
| --- | ---: | --- |
| Push/Receive | 85 | push and receive history |
| Open/Insert | 85 | opening history and entry right-palm height |
| Lift | 87 | goal displacement and entry-relative yaw |
| Hold | 89 | goal displacement, entry-relative yaw, valid-window fraction and gap |

The common 83 are 26 active joint positions, 26 velocities, object position
relative to the table, two rotation columns, six object velocities, 14 contact
measurements, skill clock and dwell. FK-derived palm poses, duplicate reach/goal
vectors, duplicate roll/clearance/load features, previous targets and unused
stage flags do not reach the Actor. The absolute-target PD controller has no
previous-command filter state. Critics additionally receive the 20 follower
positions/velocities and six DR parameters (131/131/133/135 inputs).

Both real and imagined states use the same observation function; evaluation uses
the same stage selection and deterministic Actors. Holding count/gap inputs also
expose process state missing from the previous observation contract.

## What establishes a speed improvement

An iteration is not a common unit: PPO collects 64 steps, this recipe collects 8
and spends additional compute fitting the model and imagining trajectories.
`metrics.jsonl` separates collection, model-fit and Actor/Critic wall time,
native/imagined transition counts, validation error, rejected steps and GPU usage.
All elapsed times include warmup, saving and in-process evaluation.

Every 100 iterations, deterministic evaluation uses the existing stratified
held-out skill states and up to 256 uninterrupted global-start chains. Reports
retain real contact tests, three-second holding and object-write/restoration
audits. Compare **time to the same held-out full-chain success rate** (e.g. at
least 244/256, then 255/256), not rolling reset-bank success or imagined reward.
Short timing runs establish throughput only; full convergence and seed variation
need separate native evidence. Learning may exploit imperfect contact/reward
heads despite low state error; model validation alone is insufficient.

Run CPU regression checks with `python -m pytest -q`. Tests cover SO(3), executed
commands, exact holding-window updates, stage inputs, replay wrap and validation
separation, terminal masking, TD(lambda), and nonzero Actor gradients through a
frozen model with unchanged model parameters.

## Degeneration audit and restart, 2026-11-17

R2 was stopped cleanly at **U329 / 10,780,672 transitions**, preserving its U200
best model and final checkpoint/source. Its U200 Lift validation was 491/512 but
fell to 37/512 at U300; Holding fell from 464/512 to 363/512 while model losses
remained low. There were no nonfinite transitions or process failures.

Frozen-checkpoint audits on 64 held-out starts per skill separated the causes:

| U200 Lift; independent fresh simulator processes | Success |
| --- | ---: |
| Deterministic mean | 61/64 |
| Original full Gaussian noise | 0/64 |
| One-quarter Gaussian noise | 56/64 |

The initial physical states, seed, initial Critic values and model rollout values
matched across these controls. The original all-noisy collector therefore missed
successful mean-policy Lift trajectories. In a reused simulator process the
quarter-noise result was 61/64; fresh-process results above avoid contact-cache
carryover between cases.

At U329, native Lift states after 16 steps had Critic mean **82.24**, maximum
**113**, while Holding imagined end-state values averaged **55.86**, maximum
**73**. These exceed the native skill return upper bound. The Lift model's
16-step object-position error rose from 14.9 mm (U200) to 27.8 mm (U329), reaching
120.9 mm in one audited scene. R2 trained Critic targets only on imagination,
used unbounded value/reward heads, did not weight Critic regression by survival,
and accepted Actor changes without checking native validation regression. Low
average one-step state loss did not protect against these failures.

The current recipe addresses this with native value grounding, a shorter model
horizon, bounded positive returns, balanced bootstrap gradients, mixed clean/noisy
collection and per-skill native rollback. Old neural weights/optimizers are not
used to initialize the new experiment.

The new user service is `ar5-sidemove-super-20261117-r3.service`; source is
`/home/d123/projects/DexLab-AR5-super-20261117-r3`, and output is
`/home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r3`. The old R2 service
is disabled. Source, raw audits, tests and startup verification are recorded in
[the experiment records](../../../../reports/SideMoveSuperMimic-4070/).

The same-GPU PPO timing baseline remains 19.85 s per 262,144-transition update.
This recipe collects 32,768 native transitions and imagines 16,384 per global
Actor phase. Compare time to matched native full-chain success; an update timing
ratio does not establish convergence improvement. The preserved same-seed PPO
run first passed 99% chain validation at U1700, about 41,666 s of logged active
runtime before that evaluation.

After SSH login:

```bash
systemctl --user status ar5-sidemove-super-20261117-r3.service
cat /home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r3/training/status.json
```

`guard-N.json` records per-skill rollback decisions; `eval-recovered-N.json`
records re-evaluation after any rollback. Status includes native Critic targets,
value maxima, separate reward/bootstrap gradient norms, collector cohort success,
model position RMSE and invalid-transition counts. Lingering keeps the service
running after SSH disconnect; failure resumes only its own checkpoint. The unit
writes the comparison report when it exits.
