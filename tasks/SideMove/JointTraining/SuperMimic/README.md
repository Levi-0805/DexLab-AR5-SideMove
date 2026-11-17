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

Each iteration collects eight native control steps, fits four minibatches of
eight-step autoregressive replay windows, then optimizes each Actor through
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
use ELU 512/256/128, Critics 256/128; the world model uses SiLU/LayerNorm 512/512/512.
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
