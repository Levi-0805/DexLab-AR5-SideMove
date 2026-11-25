# SideMove on the DexGym lab robot

This branch migrates the four-stage SideMove task to the complete dual-arm,
dual-hand upper body pinned from `Levi-0805/DexGym`, branch `lab`, commit
`343f1f6fdda6f24b251559627e30bb99912e8289`. Source assets and per-file SHA256
digests are in `assets/dexgym_lab/source_manifest.json`. All development and
pushes belong to `Levi-0805/DexLab-AR5-SideMove` (the repository was renamed
from `DexGym-AR5-SideMove`; the local checkout retains its original path).

## Control and model

The policy still outputs 26 absolute joint-angle targets at 50 Hz. The 14 arm
targets pass through an explicit 1 kHz PD servo; native arm drive stiffness,
damping and joint friction are zero. The twelve active hand joints retain
position drives and the twenty passive joints retain their mimic constraints.

The arm gains use the **fitted** model's `warehouse` profile from
`reports/lab_arm_pd.json`: per arm Kp=[800,800,800,800,150,150,150] and
Kd=[45,45,45,45,10,10,10]. The 3 Hz candidate profile was tested first but
its compliant wrists lost the transferred grasp under uncompensated payload.
The selected profile is a simulation configuration, not a hardware validation.
The servo interpolates the reference and limits reference speed, joint travel,
tracking lag, user torque, torque slew and total motor torque. The tracking-lag
budget is 0.12 rad, matching bare-arm reaching. Hand gains are Kp=6, Kd=0.20
with 1 Nm effort limits.

In simulation:

```
tau_user = rate_limit(clip(Kp * (q_ref - q) - Kd * dq))
tau_sim  = clip(tau_user + g_bare_arm(q))
```

Only the fourteen supplier arm links enter `g_bare_arm`. The 0.4094 kg hand and
0.0922 kg flange on each wrist remain under real gravity and receive **no
runtime gravity feedforward**. Zero net arm joint friction represents the
ideal baseline after firmware friction compensation; contact friction remains
active. No invented friction feedforward is added to a frictionless plant.
Residual friction and hand dynamics still need identification for sim-to-real.
Self-collision remains disabled, as in the original SideMove scene and
DexGym's full-model scene; the separate bare-arm reaching task enables it.
Robot/box/table contacts are simulated and checked. This task configuration
does not validate collision avoidance between robot links.

A real torque-mode callback must send `tau_user` only when firmware already
provides bare-arm compensation. This branch implements simulation and the
reusable servo functions; it does not connect to or command real hardware.

The converter retains distinct palm, finger and flange bodies for contact
accounting. It collapses only massless coordinate frames: otherwise PhysX
creates a spurious 1 kg rigid body for each zero-mass tool frame. Source URDFs
are unchanged. Generated USD and staged URDF files are local build artifacts.

Servo reference and previous user torque are part of reset/handoff state and
policy observations. Observations therefore grow from 165 to 193 dimensions,
and packed reset states from 144 to 172. Old policy weights and old physical
reset banks cannot be used directly with this model.

## Reset data and training differences

The four skills and their success contracts remain push/receive, open/insert,
lift, and a three-second hold. Handoffs preserve physics and servo state.
Old reset poses are only IK proposals, split using the original disjoint
training/holdout pools. New-model collision, contact and stability checks must
pass before a reset bank is marked qualified. Objects are never repositioned
after a qualification rollout starts.

An optional offline static preload constructs **initial PD references** for
the new compliant arms. It is used only to generate reset states. Subsequent
steps use the same arm-only compensation as training and deployment; no
additional hand/payload compensation or object assistance runs during steps.
The bank records preload parameters and provenance. A short qualified reset
does not establish three-second holding success or a learned full chain.

`SideMoveJointPPOLab.json` keeps the four independent PPO actor/critic pairs,
network sizes, learning rates, horizon, epochs, clipping and discount from PPO
Ultra. The initial configuration uses 1024 environments and inline evaluation
on the local RTX 4060 8 GB. The old 40% Push intermediate-state curriculum is
disabled until those physical states are recollected on the new model. Thus
this is a new training baseline, not a reproduction of the old four-hour run
on a 4070 Ti SUPER. All policies start with fresh network weights.

## Build and validation

Run with an Isaac Lab Python environment. Locally tested stack: Isaac Sim
5.0.0, Isaac Lab 0.45.9, Python 3.11, Torch 2.7.0+cu128. The original repository
documents Sim 5.1 / Lab 0.47.2; that newer combination has not been validated
by this migration run. `ACCEPT_EULA=Y` is required for headless startup.

```bash
python scripts/side_move/convert_lab.py --headless --device cuda:0 --force
python scripts/side_move/convert_lab.py --headless --device cuda:0 --bare --force
python scripts/side_move/validate_lab.py --headless --device cuda:0 --bare \
  --num-envs 32 --output outputs/lab_migration/bare_gravity.json
python scripts/side_move/validate_lab.py --headless --device cuda:0 \
  --output outputs/lab_migration/scene_check.json
python -m pytest -q
```

Native validation compares bare-arm gravity to independent potential-gradient
and PhysX calculations, checks palm FK, native zero arm PD, uncompensated wrist
gravity, torque limits, finite observations, untouched handoffs and isolated
partial resets. Reports are written to `outputs/lab_migration/`.

Prepare pose proposals before qualification:

```bash
python scripts/side_move/prepare_lab_candidates.py \
  --holding-multiplier 2 --holding-height-offset .05 \
  --holding-squeeze-offset .005 --holding-left-squeeze .010 \
  --output outputs/lab_migration/candidates.pt
python scripts/side_move/qualify_lab_bank.py --headless --device cuda:0 \
  --num-envs 256 --candidates outputs/lab_migration/candidates.pt \
  --output assets/reset_banks/SideMoveLabTorque-v1.pt \
  --count 256 --holdout 64 --settle-controls 60 --preload \
  --support-factor .5 --squeeze 2 --hand-preload-scale .25
```

Training requires a qualified `assets/reset_banks/SideMoveLabTorque-v1.pt` and
its matching checksum receipt. The loader rejects legacy banks and modified
pinned model inputs. Use a fresh output directory:

```bash
python scripts/side_move/joint.py check --headless --device cuda:0 \
  --config configs/SideMoveJointPPOLab.json --num-envs 64 \
  --output outputs/lab_migration/ppo_check
python scripts/side_move/joint.py train --headless --device cuda:0 \
  --config configs/SideMoveJointPPOLab.json \
  --output outputs/sidemove/lab_torque/train
```

Metrics, manifest, checkpoints and TensorBoard logs live under the selected
output directory. Held-out skill tests and no-reset chain tests determine
learned performance; PPO update completion alone is a smoke test.

The first bank targets 256 training and 64 held-out states per skill, selected
from distinct original source indices. This is smaller than the original
8192/512 bank and restricts evaluation coverage. Stage4 candidate rejection is
substantial; candidate count is increased without weakening the contact gates.
The original 99% automatic stop rule is disabled for this smaller evaluation
pool. At 1024 environments, 5000 updates represent 327,680,000 transitions;
the old 4096-environment run used four times as many transitions per update.

Holding proposals translate the initial box and both palms upward by 50 mm,
bringing the box closer to the unchanged lift goal (table top + 180 mm for
the box center). Initial inward palm offsets are 10 mm left / 5 mm right.
These are reset-pose proposals, accepted only after native free dynamics;
there is no ongoing teleportation, support constraint or extra object force.

## Recorded run, 2026-11-25

[Native checks](../reports/lab_migration/scene_check.json),
[32-pose gravity comparison](../reports/lab_migration/bare_gravity.json), and
[1024-environment PPO integration](../reports/lab_migration/ppo_check_1024.json)
passed, together with 97 pytest tests. The PPO check performs real optimizer
updates for all four skills, checks all 50 moving-body masses, and verifies
exact physical/servo state restoration after a short evaluation. These are
integration checks, not a trained-policy success result.

The first persistent learner uses source commit
`a91d286c13dc11645218ba178501b18f6eb9911d` and 1024 environments. It was initially
launched with a maximum of 5000 updates; the user subsequently set the first
round's cumulative budget to **1500 updates**. The first three updates took about 62 seconds each on the local
RTX 4060 / i7-6700 machine. Running the entire maximum budget at that rate
would take about 86 hours **before evaluation overhead**, with no convergence
guarantee. The earlier four-hour estimate belongs to a different model,
controller, curriculum and machine.

Local output directory:
`outputs/sidemove/lab_torque/20261125-warehouse-1024/`.
`status.json` is replaced after every update; `metrics.jsonl` records history;
`initial.pt` records fresh initialization; learned checkpoints and per-skill
exports are saved every ten updates. Held-out deterministic/noisy skill tests
and no-reset chains run every 100 updates. A crash writes `error.json`; a
normal or requested stop writes `exit.json` and a final `latest.pt`.

The local user service survives closing the chat:

```bash
systemctl --user status sidemove-lab-torque-round1.service
tail -f outputs/sidemove/lab_torque/20261125-warehouse-1024/learner.log
```

To request a checkpoint-preserving stop, use `systemctl --user stop` on the
same service. Resume with the training command above, the same output path,
and `--checkpoint <output>/latest.pt`. The learner rejects a changed model,
bank or training source. Runtime status is local; the checked-in validation
reports are a dated snapshot, not a live training dashboard.

## First-round budget and 500-update briefs

The first round stops at cumulative update **1500**, including the updates
already completed (98,304,000 transitions at 1024 environments × 64 steps).
To apply this limit, the learner saved update 26 and resumed from that exact
checkpoint with all four policies, critics, optimizer states and reset-bank
state. Environment episodes restart under the existing resume protocol; this
is not a new random initialization. The original launch/manifest/proof/exit
records are preserved in `resume_history/before-cap1500-update26/`.

The active command includes both `--updates 1500` and `--checkpoint .../latest.pt`;
the configuration also sets `updates: 1500`. The old transient learner service
is inactive. The active persistent user service is `sidemove-lab-torque-round1`.

An independent, CPU-only watcher, `sidemove-lab-torque-briefs`, generates briefs
at updates **500, 1000 and 1500**, without stopping or changing the learner.
The existing every-100-update native evaluations remain enabled. At each
briefing boundary the watcher:

1. Copies the exact `model-N.pt` before normal snapshot rotation can remove it.
2. Waits for deterministic skill, noisy skill and no-reset full-chain evaluations.
3. Archives those raw results and checksums, then writes `brief.md` and `report.json`.
4. Compares held-out stage/chain results with the previous brief, identifies the
   observed bottleneck, summarizes KL/learning-rate/reward diagnostics, and
   distinguishes training statistics from evaluation evidence.
5. Sends a desktop notification when available. It exits after the 1500 report.

Reports are saved under the run directory in `briefs/update-500/`,
`briefs/update-1000/`, and `briefs/update-1500/`. They are generated only after
the actual milestone evaluations complete. There are no fabricated preview
results; `briefs/watcher_status.json` records the current reporting progress.

```bash
systemctl --user status sidemove-lab-torque-briefs.service
python scripts/side_move/training_briefs.py \
  --run outputs/sidemove/lab_torque/20261125-warehouse-1024 \
  --interval 500 --final-update 1500 --watch --notify
```

Run either the service or the manual watcher, not two concurrent watchers.
These briefs analyze measured results and do not automatically change the PD,
reward, curriculum or learning rate. After update 1500, further training needs
a new decision rather than silently extending the budget.
