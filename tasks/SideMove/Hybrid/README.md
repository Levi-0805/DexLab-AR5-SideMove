# SideMove / Hybrid v2: direct BBC selection

Four independent frozen **Basic Behaviour Control (BBC)** policies perform
Push/Receive, Open/Insert, Lift and Hold. A learned **Task-Specific Control
(TSC)** selects which BBC to execute. Its action is a single integer **0–3**.
The selected BBC's absolute joint targets are executed directly at the next
50 Hz control step, using the same native control path as Joint Training.

The previous interpolation-based MP-DQN experiment is [archived](MPDQN-v1.md).
At the user's request, v2 removes the interpolation module, continuous action
parameters, duration Actor and its Adam optimizer. This is a fresh random-TSC
experiment; it does not resume the old TSC. The trained BBCs remain frozen.

## References and algorithm

| Reference | Relevance to this implementation |
| --- | --- |
| [PA-MDP](https://github.com/jiamandu/PA-MDP), `cb7254b272c3149642609d471ec7cfe83f5825fa` | Reviewed for hybrid action selection. Our BBCs have no trained continuous command interface, so v2 uses a purely discrete action space rather than adding an artificial parameter to MP-DQN. |
| [Learning Diverse Natural Behaviors for Enhancing the Agility of Quadrupedal Robots](https://nju-rlc.github.io/quadrupedal_agility/), [paper §4.5](https://arxiv.org/html/2505.09979v1#S4.SS5) | Provides the BBC/TSC hierarchy. Its latent-conditioned BBC and Hybrid-PPO teacher/student are different interfaces; we retain our four separately trained BBCs. |
| [ANYmal Parkour](https://sites.google.com/leggedrobotics.com/agile-navigation), [paper §IV-B.3](https://arxiv.org/html/2306.14874) | Trains a high-level selector around real frozen low-level skills, at 5/50 Hz. Its continuous position/heading/time commands are not added to BBCs that were never trained to consume them. |
| [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) | Online Q selects the next action; target Q evaluates it. V2 uses this discrete Double-DQN target with soft target updates and replay. |

TSC is one ELU MLP `[256,256,128]` with **four Q outputs**, a target copy and
one Adam optimizer. In evaluation, select `argmax Q(s,k)`. Training uses
epsilon-greedy exploration `.25 → .02` over two million decisions. All four
skills are always available. The physical progress one-hot is observed, but
does not mask, override or supply the selected skill. No rule action labels,
imitation loss, reference actions or pretrained TSC weights train the selector.

Physics/BBC/TSC rates remain **300/50/5 Hz**. TSC normally chooses every 200 ms;
a certified physical milestone interrupts the current decision immediately.
Switching itself has no delay or interpolation. Each 200 ms interval contains
ten fresh BBC evaluations of the current physical state, rather than holding
one joint command for the entire interval.

## Direct execution contract

The immutable [BBC-U600 export](../../../artifacts/SideMove/JointTraining/BBC-U600/manifest.json)
is unchanged: SHA-256
`ab49abe44d092e790a6724b269f2fe18ce8edad244e56efb77af5edc64322188`.
All four Actors, Critics and input-normalization buffers are frozen. BBCs run
their deterministic means; TSC's discrete skill choice provides exploration.

Each BBC receives its original 165-feature view and emits 26 absolute
zero-relative joint positions after its own stage-specific scale mapping.
Candidate views retain the appropriate current box-relative hand geometry,
object target, clock normalization and skill one-hot. Selecting a skill does
not reset physical references or success history. The view for the certified
phase must match the original joint implementation exactly.

Decoded physical targets pass directly to the native environment API. The
API expects actions in the certified phase's normalized units, so the wrapper
performs a scale-unit conversion and the original joint-limit clipping. It
does not mix BBC outputs, extrapolate a trajectory, rate-limit a target or
change a pose to complete a handoff. Each tick measures the actual motor
target against the selected BBC's decoded target; only floating-point scale
conversion roundoff (maximum allowed `2e-6` rad) is accepted.

TSC observes **354 features**, down from 408: native BBC physical observation,
previous selected skill, previous command velocity, bounded progress maxima,
episode/switch age, complete chronological 150-sample holding history and its
counters, and reset origin. All interpolation start-position, start-tangent,
duration and elapsed-time features have been removed. Command velocity is
observed/measured for the existing small acceleration cost; it does not filter
or modify the action.

## Fixed full-task reward and physical progress

V2 retains v1's task reward coefficients and success predicates to isolate
the action-interface change. There is one whole-task Q function and one fixed
reward recipe, not four separately trained stage reward functions.

| Term | Reward |
| --- | --- |
| Final valid 3-second hold | `+10` once; terminate |
| Ordered physical milestone 1 / 2 / 3 | `+.5` each, once |
| New maximum of current physical progress | `.125 * max(0, score - previous_max)`; at most `.5` across all four phases |
| Drop, unsafe/invalid state or deadline | `-3` once; terminate |
| Time | `-.02/50` per 50 Hz tick |
| Measured command acceleration | `-.00001 * min(mean((acceleration / 50 rad/s²)^2),4)` per tick |

The four progress measures cover table-relative rightward displacement,
opening/insertion with real bilateral underside support, whole-box lift and
table unloading, and valid holding-window completion. Scores are bounded to
`[0,1]` and initialized at each reset/phase entry. Returning to a previous
state cannot pay again. Reward means and standard deviations are logged by
physical phase as well as across the whole pool.

Original physical milestones remain .3 s Push/Receive, .3 s Open/Insert,
.5 s Lift, and SideHold-v2's 3-second window: at least 95% valid samples,
at most 100 ms contact gap, genuine bilateral long-finger underside load,
palm or spatially verified thumb-side support on each hand, real table
clearance/unloading, and the original pose/velocity/collision limits. The
task deadline remains 36 s with the original per-phase deadlines. These rules
certify progress; they do not choose the next BBC in TSC training/evaluation.

SMDP replay stores the actual ticks each choice executes, including early
milestone/failure boundaries. For each decision,
`R=sum(gamma_control^i*r_i)` and `discount=gamma_control^ticks`, with
`gamma_control=.995^(1/10)`. Physical milestones bootstrap into the same
whole-task Q; true episode failures/timeouts/successes do not. Terminal
observations enter replay before physical reset.

## Reset banks and metrics

The frozen validated SideHold-v2 bank is unchanged: 8,192 full physical states
per origin plus 512 holdouts. Reset origins remain `.4/.2/.2/.2` for global,
Stage1 terminal, Stage2 terminal and Stage3 terminal. Exact certified physical
handoffs from the new TSC may replace up to half of successor starts. Old v1
online buffers are not loaded. The immutable seeds remain available.

Global-start full-chain success is reported separately from suffix-bank
success. Periodic deterministic evaluation runs 64 distinct held-out global
starts with the learned selector, forbids object-state writes, and restores
physical/task/RNG state before continuing training. Rule selection exists only
in the explicitly named `baseline` mode, for checking the frozen BBC chain.

## Reproduce

Use the configured Isaac Lab Python from this branch's repository root:

```bash
# Native direct-switch rule baseline, no learned scheduler.
python scripts/side_move/hybrid.py baseline --headless --num-envs 64 \
  --output outputs/sidemove/hybrid/direct-v2/baseline

# Native optimizer updates, direct-command measurement and BBC immutability.
python scripts/side_move/hybrid.py check --headless --num-envs 128 \
  --control-steps 60 --output outputs/sidemove/hybrid/direct-v2/check

# Random discrete TSC; frozen trained BBCs; fresh optimizers and replay.
python scripts/side_move/hybrid.py train --headless --num-envs 1024 \
  --config configs/SideMoveHybrid.json \
  --output outputs/sidemove/hybrid/direct-v2/train

python scripts/side_move/hybrid.py evaluate --headless --num-envs 64 \
  --checkpoint outputs/sidemove/hybrid/direct-v2/train/latest.pt \
  --output outputs/sidemove/hybrid/direct-v2/evaluation
```

Replay capacity is 262,144; warmup is 16,384 stored decisions; batch size is
1,024. Four Q updates run every ten control ticks. Q Adam rate remains `3e-4`,
target mixing `.005`, and loss is Huber with gradient norm capped at 10.
Checkpoints are atomic, every 1,000 ticks and on SIGTERM; evaluation runs every
5,000 ticks. A checkpoint rehashes the frozen BBC and rejects any mutation.
Resume restores Q/target/Adam, RNG and successor banks, with new physical
episodes and a fresh replay buffer. Configuration/source fingerprints must
match. Old MP-DQN checkpoints are incompatible and are never loaded here.

The local output root is
`/home/jiamandu/dexlab-ar5-experiments/sidemove-hybrid-tsc-direct-20261111-v2`.
Its persistent user unit is
`ar5-sidemove-hybrid-tsc-direct-20261111-v2.service`; user lingering keeps it
alive after terminal logout. Deployment files are in [`deployment/`](deployment/).

```bash
systemctl --user status ar5-sidemove-hybrid-tsc-direct-20261111-v2.service
tail -n 1 /home/jiamandu/dexlab-ar5-experiments/sidemove-hybrid-tsc-direct-20261111-v2/training/metrics.jsonl
```

## Verification

The complete CPU suite passes **100 tests**, including immediate direct BBC
execution, partial skill selection without physical writes, unchanged targets
when reselecting a skill, non-farmable progress rewards, replay alignment,
real-duration terminal discounts, four-output action coverage and correct
Double-DQN online-selection/target-evaluation separation.

The native 128-environment check performed **16 actual Q optimizer updates**
and verified that all BBC weights/buffers stayed identical. On-phase BBC
observation/action differences and milestone physical-state write error were
zero. Direct-command conversion roundoff was at most **2.3842e-7 rad**.
Native baseline and startup receipts are recorded under
[`reports/SideMoveHybrid/`](../../../reports/SideMoveHybrid/). Learned full-chain
performance must be read from the new run's evaluations, not the archived BBC
or MP-DQN-v1 results.

The new direct-switch native rule baseline completed **62/64** full global
holdout chains, matching the archived hard-switch result. Each of those 62
completed every subsequent physical milestone. Actual command targets matched
the BBC's decoded targets exactly on this baseline, with zero object writes,
zero lift/hold underside-contact loss and zero physical restoration error.
This is a frozen-BBC feasibility result, not the new TSC's learned success rate.

The [startup receipt](../../../reports/SideMoveHybrid/startup.json) verifies a
fresh empty TSC Adam state, online/target Q equality at initialization, empty
new successor buffers, matching source hashes, an active v2 service and the
stopped/disabled v1 service. At tick 500 the new learner had performed **136 Q
updates**, with wins by reset origin `[0,2,4,4]`. Full global-start success was
still zero; these early exploration outcomes are not a convergence result.
