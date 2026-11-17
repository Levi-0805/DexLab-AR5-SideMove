# SideMove Joint Training with analytic world-model gradients

The `super` branch adds `configs/SideMoveJointSuperMimic.json`. The four independent
Actors and Critics learn through **one shared differentiable world model**. Native
PhysX remains the source of training transitions and every reported task success.
The existing PPO configuration remains available as the comparison experiment.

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
16 imagined steps. Model and Critic parameters are frozen inside the Actor
objective while **input derivatives remain connected**. The objective is the
discounted reward plus the surviving terminal Critic value. Critics regress to
detached TD(lambda) targets from those same imagined trajectories. There are no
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

One model covers the full 46-DOF physical state, including mimic deflections and
velocities. Its inputs include executed, clipped 26-joint motor commands, the
table pose and all six actual randomization parameters. Transitions are captured
**before handoffs and automatic resets**. Replay windows include the terminating
transition and mask subsequent rows. Five percent of scene indices are held out
from fitting and normalization for model validation. Actors remain frozen during
the initial 64 iterations and whenever validation error exceeds configured limits.
Real successes, evaluation starts and real-handoff bank promotion rules are unchanged.

Actor and Critic MLPs retain separate parameters and optimizers per skill. Actors
use ELU 512/256/128, Critics 256/128; the world model uses SiLU/LayerNorm 1024/1024/1024.
FP32 integration/statistics and final Actor projection preserve small absolute
joint commands; optional BF16 is confined to MLP operations. Actor step acceptance
bounds the change on replay starts in units of calibrated exploration deviations;
rejected steps restore weights and Adam moments and reduce that Actor's rate.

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

## RTX 4070 Ti SUPER experiment, 2026-11-17

The current persistent user service is `ar5-sidemove-super-20261117-r2.service`;
source is `/home/d123/projects/DexLab-AR5-super-20261117-r2`, and the output root is
`/home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r2`. Lingering is enabled;
disconnecting SSH does not terminate training. The unit resumes only its own
checkpoint after failures and writes a comparison report when it exits.

The [startup records](../../../../reports/SideMoveSuperMimic-4070/startup.json),
[source fingerprint check](../../../../reports/SideMoveSuperMimic-4070/deployed-source-verification.json),
and [timing/convergence comparison](../../../../reports/SideMoveSuperMimic-4070/comparison.json)
are snapshots, not live status. CPU regression: 104 tests passed. All deployed
source fingerprints are checked against the committed training version. The
preliminary 128-scene native adapter smoke completed four updates per Actor with
nonzero gradients, evaluated native skill/full-chain starts, and measured zero
object writes and zero state-restoration error. Its model-quality thresholds were
relaxed only for that execution smoke. Formal training uses committed thresholds
and the complete 64-iteration warmup.

The [preliminary run](../../../../reports/SideMoveSuperMimic-4070-v1/comparison.json)
was stopped and preserved at U200 after the model-validation guard froze the
Actors. Its normalization statistics had reached a two-million-sample cap near
U64, before later contact-distribution changes; four model-fitting batches were
insufficient. The current recipe keeps model statistics adapting for up to 200
million samples, uses a wider model with an activation at every hidden layer,
and increases fitting automatically after poor validation. Actor statistics
remain frozen after warmup. The preliminary 3.1 s update timing is **not** a
successful convergence result for the current recipe.

The same-GPU fresh-weight PPO timing run completed 12 updates at **19.85 s median**.
PPO collects 262,144 native transitions per update; this recipe collects 32,768
and imagines 32,768 per global policy phase. Compare the current recipe's
measured phase times in the linked report. Convergence improvement has **not**
been established by faster iterations. The archived same-seed PPO random run
first evaluated at least 99% full-chain success at U1700, with about 41,666 s
logged active runtime before that evaluation, rather than an assumed eight-hour
reference.

The revised run passed U150 with 86 accepted updates for each Actor, 2,400 model
optimizer steps, finite saved parameters and 4,669,200 samples in the continuing
model normalizers. Its first U100 evaluation scored 464/2048 held-out skill
starts and 0/256 uninterrupted chains; both object-write count and training-state
restoration error were zero. Early full updates take about 3.6 s. These are
startup/throughput results; training remains in progress and no matched-success
convergence speedup is claimed.

Inspect the running experiment after SSH login:

```bash
systemctl --user status ar5-sidemove-super-20261117-r2.service
cat /home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r2/training/status.json
```

Refresh the comparison at any time:

```bash
python3 scripts/side_move/compare_supermimic.py \
  --ppo /home/d123/dexlab-ar5-experiments/sidemove-super-20261117/baseline/training \
  --trial /home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r2/training \
  --ppo-reference /home/d123/dexlab-ar5-experiments/sidemove-joint-sidehold-random-20261111-v1/training \
  --output /home/d123/dexlab-ar5-experiments/sidemove-super-20261117-r2/comparison.json
```
