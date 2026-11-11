# Archived SideMove / Hybrid v1: MP-DQN with interpolation

**Historical experiment, stopped at the user's request on 2026-11-11.**
The current [direct-selection implementation](README.md) removes the
interpolator, all continuous action parameters and the duration Actor. The
commands and design below apply to Git commit `ffd807e`, not the current branch.
The old local service is stopped and disabled; its final checkpoint at control
tick 4666 / 1804 optimizer updates and source archive remain in the v1 output
directory. Its weights and replay are not used to initialize direct v2.

The four independent policies produced by [Joint Training](../JointTraining/README.md)
are the **Basic Behaviour Control (BBC)** layer: Push/Receive, Open/Insert,
Lift, and Hold. **Task-Specific Control (TSC)** learns which BBC to execute and
how long to blend into its physical joint targets. Only TSC is optimized.
The full robot, box, gravity, contact sensors and native PhysX simulator remain
in the training loop; this is not a kinematic routing approximation.

## References and algorithm choice

| Reference | Relevant method | Adaptation here |
| --- | --- | --- |
| [PA-MDP](https://github.com/jiamandu/PA-MDP), `cb7254b272c3149642609d471ec7cfe83f5825fa` | Parameterised actions; MP-DQN separates each action's continuous parameters in the Q network | Four discrete BBCs, one transition-duration parameter per BBC, batched multi-pass Q |
| [Learning Diverse Natural Behaviors for Enhancing the Agility of Quadrupedal Robots](https://nju-rlc.github.io/quadrupedal_agility/), [paper §4.5](https://arxiv.org/html/2505.09979v1#S4.SS5) | Frozen BBC controlled by a Hybrid-PPO TSC; privileged teacher followed by depth-student learning | Adopt the BBC/TSC hierarchy and hybrid action interface; no GAIL, style latent, perception student or discriminator is introduced |
| [ANYmal Parkour: Learning Agile Navigation for Quadrupedal Robots](https://sites.google.com/leggedrobotics.com/agile-navigation), [paper §IV-B.3](https://arxiv.org/html/2306.14874) | Five frozen locomotion policies; a hybrid PPO navigation policy at 5 Hz chooses a skill and continuous position/heading/time commands | Run real frozen BBCs at 50 Hz with a learned 5 Hz outer loop; use transition duration because these BBCs were not trained with commanded latent/pose inputs |
| [Multi-Pass Q-Networks](https://arxiv.org/abs/1905.04388), Bester, James and Konidaris, 2019 | Remove dependence of Q for one discrete action on other actions' parameters | Mask other duration slots on four batched forward passes and take diagonal Q outputs |

**Chosen TSC: MP-DQN**, with Double-DQN action selection and soft target
updates. Four actions and four scalar parameters form a small, explicitly
parameterised action space. Reusing transitions through replay is attractive
when running the physical robot simulation is expensive. PA-MDP's small-action
comparison also motivates trying this before HyAR, which introduces an
unnecessary learned latent action model here. Hybrid-PPO is a credible
alternative, used by both robotics papers; its effectiveness in those tasks
does not establish which algorithm will converge faster on SideMove. This
implementation is an adaptation, not a reproduction of their complete systems
or PA-MDP's n-step/inverting-gradient training recipe.

The two new networks are independent ELU MLPs `[256,256,128]`: a Q network
and a deterministic duration actor. Each has its own Adam optimizer; all BBC
Actors, Critics and observation-normalization buffers are frozen. The BBCs
execute deterministic means. Exploration is confined to TSC: epsilon-greedy
skill choice `.25 → .02` over two million decisions, plus normalized duration
noise `.1` (3 ms). Decision intervals are 200 ms and are interrupted immediately
at a certified physical milestone. All four skills are always legal: the
progress one-hot is observed but never used as a skill-selection mask.

## BBC snapshot and input contract

[`BBC-U600`](../../../artifacts/SideMove/JointTraining/BBC-U600/manifest.json)
is an immutable export of the evaluated 4090 joint learner. The 8 MB policy
file includes four independent Actor/Critic pairs and their fixed input
statistics, with no optimizer state. Its SHA-256 is
`ab49abe44d092e790a6724b269f2fe18ce8edad244e56efb77af5edc64322188`.
All 60 deployed source fingerprints matched the archived main-branch source.
The 4090 evaluation reported **255/256** uninterrupted deterministic chains;
these are rule-scheduled BBC results, not TSC results.

Each BBC still consumes its trained 165-dimensional input and produces 26
absolute zero-relative joint targets. Equal input/output dimensions do not
imply identical feature semantics: candidate views recompute the selected
BBC's **current box-relative hand geometry**, object goal and clock
normalization, as well as its one-hot. They retain the certified physical
phase's entry pose and histories; off-phase dwell is zero. Selecting a BBC
does not reset a reference, history or success timer. The on-phase view must
match the original native joint observation and action exactly.

TSC receives 408 bounded state features: the native physical observation,
certified progress one-hot, previous selected skill, command velocity, four
running progress maxima, episode/switch age, complete chronological 150-bit
hold history and counters, transition start target/tangent/duration/age, and
reset origin. Including the running maxima and hold history avoids hiding
reward/window memory from the learner. There is no camera policy in this
version; observations are simulator state.

## Physical transitions

The hybrid action is `(BBC index k, duration tau_k)`, where
`tau_k = .02 + .03 * (parameter_k + 1)` seconds, bounded to **20–80 ms**.
Each BBC mean is decoded with **its own stage's action scale** into radians
before interpolation. The command is divided by the certified phase's scale
only when calling the unchanged native simulation API. Mixing raw normalized
BBC actions would use inconsistent physical units and is prohibited.

On a skill switch, snapshot the current joint command `q0` and command
velocity `v0`, with the starting tangent bounded to ±2 rad/s. Over the selected
duration use `w(u)=10u^3-15u^4+6u^5` and
`q_cmd=(1-w)*(q0+v0*t)+w*q_BBC(current_state)`, then apply native joint limits.
This gives a short position-continuous transition with a bounded starting
tangent; it does not claim globally continuous measured acceleration under
discrete sampling, moving BBC targets and limit clipping. Re-selecting the
same skill preserves its existing transition and does not add continuous lag.
A physical milestone also starts a transition because BBC reference semantics
change at that boundary, without forcing which BBC to choose next.

Physics/control/TSC rates are **300/50/5 Hz**. Every TSC decision is stored as
an SMDP transition with its **actual** number of executed control ticks:
`R=sum(gamma_control^i*r_i)`, `discount=gamma_control^duration`, and
`gamma_control=.995^(1/10)`. A milestone or failure can end it before ten
ticks. Terminal observations enter replay before a reset; failed/expired
episodes do not bootstrap. A milestone itself does bootstrap into the same
whole-task Q function. There is no rule-driven selection of the next BBC.

## One fixed reward for the entire task

There is **one task objective and one reward recipe**, fixed throughout the
run. TSC does not optimize the four BBC dense rewards or four stage Critics.
The phase only specifies the next required physical milestone and which
physical quantity measures its progress.

| Term | Reward per 50 Hz control tick / event |
| --- | --- |
| Complete final valid 3-second hold | `+10` once, then terminate |
| Complete physical milestone 1, 2 or 3 | `+.5` once per ordered milestone |
| New best physical progress in the current phase | `.125 * max(0, score - previous_max)`; at most `.5` across all four phases |
| Drop, invalid joint state, physical failure or timeout | `-3` once, then terminate |
| Elapsed time | `-.02/50` per tick |
| Joint-command acceleration | `-.00001 * min(mean((acceleration / 50 rad/s²)^2), 4)` per tick |

Progress scores are bounded to `[0,1]`: table-relative rightward movement;
natural gap plus bilateral long-finger support; whole-box clearance and real
table unloading with bilateral support; and valid holding-window completion.
Each score starts at its reset/entry value, so a good sampled initial state
does not deliver an immediate progress windfall. A return to an old state
cannot pay again. This is a small bounded auxiliary term, not a potential
whose decay supplies standing income. Completion dominates it and the
milestone rewards. The command penalty is deliberately small and capped;
it does not impose a new global arm velocity filter.

Physical milestone success predicates and dwells remain unchanged from the
archived BBC: .3 s push, .3 s insertion, .5 s lift, then SideHold-v2's **3 s,
95% valid samples, at most 100 ms contact gap**, palm **or verified thumb-side**
support on each hand, real long-finger underside load and genuine table
clearance/unloading. The full task has a 36 s deadline, with the original
per-phase physical deadlines as well. No stage reward curriculum or later
success-threshold relaxation is scheduled. Reward means/stds are logged both
globally and by physical phase, making imbalance visible instead of hiding
it behind adaptive scaling.

## Resets and honest success metrics

Use the frozen validated SideHold-v2 banks: 8,192 physical starts per origin
and separate 512-state holdouts. Initial reset origins have probabilities
`.4/.2/.2/.2` for global / Stage1 terminal / Stage2 terminal / Stage3 terminal.
Certified predecessor endpoints generated by the current TSC are retained
unchanged in bounded successor buffers and can replace at most half of
successor resets. Joint velocities, motor targets, object state and DR are
preserved; no IK, settling or retargeting edits a captured endpoint.

Physical milestones update only task labels/history/references. There is no
restore between stages. Successful suffix-bank episodes are reported by reset
origin and **never counted as full global-start chains**. Periodic evaluation
starts from 64 distinct global holdout records, disables TSC exploration, uses
the learned scheduler, prohibits object-state writes, and restores physical
and task/controller state before training resumes. The full four-skill
sequence is certified even if TSC uses different BBCs along the way.

## Run and inspect

From the repository root, with the configured Isaac Lab Python:

```bash
# Same held-out global starts: hard-switch and smooth rule-scheduled baselines.
python scripts/side_move/hybrid.py baseline --headless --num-envs 64 \
  --hard-switch --output outputs/sidemove/hybrid/baseline-hard
python scripts/side_move/hybrid.py baseline --headless --num-envs 64 \
  --transition-seconds .04 --output outputs/sidemove/hybrid/baseline-smooth

# Actual native simulation, TSC optimizer updates and immutable-BBC checks.
python scripts/side_move/hybrid.py check --headless --num-envs 128 \
  --control-steps 60 --output outputs/sidemove/hybrid/check

# Cold TSC, frozen trained BBC. No --checkpoint or rule action labels.
python scripts/side_move/hybrid.py train --headless --num-envs 1024 \
  --config configs/SideMoveHybrid.json --output outputs/sidemove/hybrid/train

# Deterministic learned-scheduler full-chain evaluation.
python scripts/side_move/hybrid.py evaluate --headless --num-envs 64 \
  --checkpoint outputs/sidemove/hybrid/train/latest.pt \
  --output outputs/sidemove/hybrid/evaluation
```

`metrics.jsonl` / `status.json` distinguish origin success, skill selections,
physical milestones, Q targets/losses, actor gradients and reward moments.
Replay holds 262,144 decisions on the GPU. Batch size is 1,024; perform four
gradient updates every ten native control ticks after 16,384 replay entries.
Actor/Q Adam rates are `1e-4/3e-4`, target mixing `.005` and Huber Q loss.
Every checkpoint rehashes the entire frozen BBC bundle and rejects any change.
`check` reduces replay/warmup sizes only for an executable short validation.

Resume passes this run's own `--checkpoint`. Config and Python source hashes
must agree. Neural networks, both optimizer states, RNG and successor buffers
resume; replay and simulator episodes start fresh. This is explicitly a
learner restart, not a bitwise-continuous simulation resume. Checkpoints are
written atomically, and SIGTERM saves a final checkpoint. An existing run
cannot silently start over without specifying its checkpoint.

## Verification and current run

The local run uses an **RTX 5060 Ti 16 GB**. Native baseline, short optimizer
checks and startup receipts are stored under `reports/SideMoveHybrid/MPDQN-v1/`.
Learned TSC performance must be read from its own full-chain evaluations;
the pretrained BBC baseline is only a feasibility reference.

| Native global-holdout baseline (64 starts) | Hard switch | 40 ms transition |
| --- | ---: | ---: |
| Complete chains | 62/64 | 61/64 |
| Passed Stage1 / Stage2 / Stage3 / Stage4 | 62 / 62 / 62 / 62 | 61 / 61 / 61 / 61 |
| Command velocity, 95th percentile (rad/s) | 2.305 | 2.115 |
| Command acceleration, 95th percentile (rad/s²) | 163.409 | 144.222 |
| Bilateral underside contact loss in lift/hold | 0 | 0 |
| Object writes / physical restoration error | 0 / 0 | 0 / 0 |

The sample is small, and the surviving cohorts differ. These measurements
establish physical feasibility and do not prove a success-rate improvement
from smoothing. Both baselines completed every chain that passed Stage1.
On-phase observations and actual decoded BBC targets both matched the native
implementation with **zero error**. The short 128-environment native check ran
**16 actual TSC optimizer updates**, retained all frozen BBC weights/buffers
exactly, and produced finite observations. All **99 CPU tests** passed,
including parameter isolation, real-duration terminal targets, physical
transition units, replay alignment and partial-reset isolation.

The former local process used the persistent user unit
`ar5-sidemove-hybrid-tsc-20261111-v1.service`, installed from
[`deployment/`](deployment/). User lingering is enabled, so closing the
terminal does not terminate training. Its output root is
`/home/jiamandu/dexlab-ar5-experiments/sidemove-hybrid-tsc-20261111-v1`.
The [startup receipt](../../../reports/SideMoveHybrid/MPDQN-v1/startup.json) verifies
empty initial TSC Adam states and source hashes. At control tick 750 the new
learner had completed **236 optimizer updates**, with 16 successes from Lift
starts and 13 from Hold starts. Global-start complete-chain successes were
still **zero**. These early exploration results are not a convergence claim.

```bash
systemctl --user status ar5-sidemove-hybrid-tsc-20261111-v1.service
tail -n 1 /home/jiamandu/dexlab-ar5-experiments/sidemove-hybrid-tsc-20261111-v1/training/metrics.jsonl
```
