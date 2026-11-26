# SideMove / Joint Training PPO Ultra on the current DexGym lab model

This is the original four-stage SideMove task migrated to the fitted lab robot
and the PhysX implicit-PD training configuration published by DexGym on
2026-11-26. It is not SafeGoalReaching, and it does not replace the task's Ultra
learner with DexGym's default RSL-RL reaching learner.

Pinned DexGym source: `d543ab109c5e45ee2f203e8b01a978edd547cbcc` (14:41 CST).
The read-only upstream was copied into the user's
`Levi-0805/DexGym:lab-20261126-native-pd` branch. Changes to SideMove belong to
`Levi-0805/DexLab-AR5-SideMove:ultra-native-pd-20261126`.

## Scope and preserved task

- The four private actor/critic pairs retain the original 512/256/128 networks,
  PPO optimizer implementation, learning rates, clipping, discount, GAE,
  horizon 64, minibatch 8192, and five epochs.
- Policy observations remain 165-dimensional, actions are 26 absolute joint
  angles, and physical handoffs preserve state without moving the box.
- The original stage rewards, gates, failure rules and three-second side-support
  holding contract are unchanged. The 40% Push curriculum remains enabled.
- Target data sizes remain 8192 training and 512 held-out states per stage.
  The three Push phase quotas match the original curriculum. New-model physical
  measurements replace unqualified transferred poses rather than dropping
  the curriculum or reducing the target bank to 256 states.
- Policies start from new random weights. Historical teacher data are used only
  as reset proposals, never as action supervision or loaded training weights.

The 2026-11-25 `lab-torque-v1` run and its 2026-11-26 afternoon server migration
are archived baseline experiments. They are not the implementation in this
branch. The separate noon Ultra migration on the server is preserved.

## Simulation and real torque control

The new simulation uses 50 Hz policy actions, 200 Hz physics (four substeps),
and eight/four PhysX position/velocity iterations, following the new implicit
baseline. PhysX solves the arm PD drives. The fitted assembly uses DexGym's
`warehouse` arm gains (per side Kp 800/800/800/800/150/150/150 and Kd
45/45/45/45/10/10/10), and its B06 drives use Kp 6, Kd 0.20, effort limit 1 Nm.
The low-stiffness 3 Hz fitted candidate was checked during development; its
transferred holding starts did not maintain the required contacts. The selected
gains are a recorded simulation choice, not identified hardware parameters.

The limited reference follows the published implicit recipe: interpolation,
speed limits, supplier position limits and 0.12 rad tracking lag. The deployable
explicit host PD remains in `ar5/lab_control.py` and runs at 1 kHz. A real
torque callback sends only user PD torque when firmware supplies bare-arm
gravity/friction compensation.

For ideal bare-arm gravity compensation in implicit simulation, **only the
fourteen original arm bodies have gravity disabled**. Their masses and inertias
remain active. Each hand's 0.4094 kg and flange's 0.0922 kg retain gravity. The
box retains gravity. No hand/flange gravity or additional payload feedforward
is added during training steps. Joint friction residual is the ideal zero
baseline; surface/contact friction remains active.

The implicit solver is an approximation to the deployable explicit servo. It
does not reproduce the explicit user-torque slew limiter or every 1 ms event.
Its drive effort cap is not proof of identical real motor total-torque clipping.
Explicit-servo/sim-to-sim and hardware validation are still needed before
deployment. Articulation self-collision remains disabled, as in the published
new lab baselines.

J5 and J7 use the upstream 10/5-piece wrist collision decomposition, applied as
a separate USD layer over the fitted articulation. The other robot colliders,
hands, flanges, masses, joints and mimic constraints are retained. All real
robot/box/table contacts remain subject to the original task gates.

## Input generation and its limits

The noon migration's files explicitly report `physics_validated: false`.
Kinematic transfer alone is insufficient to treat those records as new-model
contact evidence. The native input builder therefore:

1. Retains disjoint original training/held-out source pools and original group
   quotas. It never fills held-out data from training poses.
2. Treats transferred positions, targets and historical curriculum phases as
   proposals. Holding proposals may adjust initial palm positions and height
   to avoid flange/box collisions; task success thresholds are not changed.
3. Generates static initial PD references offline, then freezes targets and
   runs free PhysX contact dynamics. No object state is written after restore.
4. Requires the original entry/holding gates over the last three samples before
   accepting a measured state. Repeated proposals receive independent domain
   draws; source indices, collection attempts and acceptance are recorded.
5. Measures Push phases against the original contact/progress thresholds.
   These are remeasured historical phase proposals, not evidence of freshly
   completed new-model teacher trajectories. Historical group labels describe
   source provenance, not current-policy predecessor terminals.
   The receiving-support phase also draws fresh original-range domain values
   around already measured native contacts. It must pass two further free
   replay checks; original source indices are retained for every new draw.
6. Publishes checksum receipts only when all stage and curriculum quotas have
   been filled. The learner rejects banks without native physical qualification
   or with changed physics/model fingerprints.

An additional replay pass restores accepted snapshots and checks them again
under the same free dynamics. Native implicit reset restores the stored motor
target as the bounded drive reference; replacing it with measured position
would temporarily remove the PD error carrying the load. Ongoing stage
handoffs still preserve the reference without a reset. The engine uses the
repository's local floor asset, avoiding online default-environment loading.

Input records include unique historical pose-source counts. Several new domain
draws can share one source pose; 8192 measured records do not imply 8192
independent predecessor trajectories. Original teacher trajectory success is
archived as historical provenance, not attributed to the new model.

Offline static-reference construction is input generation, not a runtime
payload compensation controller. Moving an initial holding proposal is a reset
operation; there is no ongoing box assistance. Passing an entry check does not
establish learned task success. The principal evaluation remains a complete,
no-reset chain from the original first-stage holdouts.

## Reproduction

Use an Isaac Lab Python environment; this host uses Isaac Sim 5.0, Isaac Lab
0.45.9 and Torch 2.7.0+cu128. The upstream documents a newer Isaac Lab stack;
compatibility must be checked on that stack separately.

```bash
python -m pip install -e '.[native-collision]'
python scripts/prepare_lab_assets.py
python scripts/prepare_native_collisions.py --headless --device cuda:0
python scripts/side_move/prepare_lab_banks.py \
  --source-root . --output outputs/sidemove/lab-proposals
```

The input-builder configuration must point to the transferred proposal files
and matching receipts. The builder writes a separate output directory and
never overwrites the original source banks.

```bash
python scripts/side_move/build_native_ultra_banks.py --headless --device cuda:0 \
  --config configs/SideMoveJointPPOUltraLab.json \
  --proposal-bank outputs/sidemove/lab-proposals/SideMoveJointSideHold-Lab.pt \
  --proposal-push outputs/sidemove/lab-proposals/SideMovePushUltra-Lab.pt \
  --output outputs/sidemove/native-inputs --num-envs 512
```

After the completed native banks and matching receipts are installed at the
configured `bank_path` and `push_starts_path`:

```bash
python scripts/side_move/joint.py check --headless --device cuda:0 \
  --config configs/SideMoveJointPPOUltraLab.json --num-envs 4096 \
  --output outputs/sidemove/native-check
python scripts/side_move/joint.py train --headless --device cuda:0 \
  --config configs/SideMoveJointPPOUltraLab.json --updates 1500 \
  --output outputs/sidemove/ultra-native-pd
```

The first round is capped at 1500 updates. Held-out skill, noisy-skill and full
chain evaluations run every 100 updates. Reports at 500/1000/1500 must use
those completed evaluations. A four-hour runtime is not assumed for a new
model, physics configuration or shared server GPU.

## Verified server run, 2026-11-26

The fresh learner started at 17:11 CST in
`/home/shizhanxu/DexLab-SideMove-Ultra-nativepd-20261126`, with PID 454373,
4096 environments, horizon 64 and minibatch 8192, on RTX 3090 GPU 6.
Two full updates and 524288 samples were verified at 17:13:51; their durations
were 50.91 and 56.10 seconds. This is substantially slower than the historical
four-hour run. No old policy or Adam state was loaded. The noon learner was
still alive; the afternoon baseline remained stopped with its update-1056
checkpoint preserved.

The committed `assets/reset_banks/*-LabNative.pt` files are the actual qualified
inputs for this run, with matching receipts. Their fingerprints describe the
recorded server assets. Rebuild/replay the data when physical assets or the
controller change. The receiving curriculum's 2041 records use 128 distinct
historical pose sources with fresh native domain draws. This narrower pose
coverage remains a limitation; it is not 2041 independent teacher trajectories.

The [recorded checks and launch evidence](../reports/UltraNativePD/migration-plan.json)
include mass/FK validation, physical entry tests, four actual PPO smoke updates,
random-initialization proof and training manifests. All 67 remaining source
fingerprints match this branch. The one preparation-only difference is recorded
in [source verification](../reports/UltraNativePD/source-verification.json): the
running directory retains an older, unused asset-preparation script, archived
as text for its exact checksum. It was not executed for the current launch.
The cached base USD uses unchanged model inputs from 1322cd1; current control,
floor and wrist collision decomposition use d543ab1. Live runtime files were
kept unchanged after launch.

The server generates and archives briefs at 500/1000/1500 updates. A separate
relay copies completed briefs to this desktop and raises a desktop notification.
Training and report generation continue if that relay is offline. Passing these
startup checks establishes a valid running migration, not learned full-chain
success or real-robot validation.

## User-assigned experiment numbers: 2 and 3

At the user's request on 2026-11-26, the stopped afternoon baseline was resumed
on physical GPU 5. The active experiments are:

| Code | Physical GPU | Training implementation | Resume/start | First-round limit |
| --- | --- | --- | --- | --- |
| 2 | 5 | Existing `sidemove-lab-torque-v1`: explicit 1 kHz PD, 193 observations, no Push curriculum, 1024 environments, minibatch 16384 | Full update-1056 checkpoint, including Adam and replay-bank state | 1500 cumulative updates |
| 3 | 6 | This native PhysX PD Ultra migration: 200 Hz physics, 165 observations, 40% Push curriculum, 4096 environments, minibatch 8192 | Fresh random policies | 1500 updates |

Experiment 2's 72 recorded source fingerprints and reset-bank checksum were
checked before resume. Its original configuration and policies were retained;
the GPU binding and checkpoint/target-update CLI arguments changed. The exact
update-1056 checkpoint and preceding launch metadata were archived before
continuation. At 18:05 CST, experiment 2 had advanced to update 1059 and
experiment 3 to update 71; their compute PIDs were verified on GPUs 5 and 6.
The [operational receipt](../reports/SideMoveRuns/20261126-versions-2-and-3.json)
records their launch, restoration proof and progress. The earlier noon learner
had already exited at update 666 and was not restarted by this action.

Experiment 2's existing update-500/1000 briefs and exact checkpoints were
recovered from the original local run. Its report watcher merges historical
metrics through update 1032 with server continuation records, without editing
the learner's metric file. Its next brief is at update 1500; it uses a separate
relay and desktop notification from experiment 3. Both experiments keep their
own held-out skill/noisy/full-chain evaluations. Their different input banks
and curricula prevent interpreting raw training-success rates as a controlled
comparison between the two methods.
