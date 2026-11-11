# SideMove joint training: Stage4 side-support retention (v2)

This experiment keeps the four independent LHTB Actor/Critic pairs and fixes the mismatch between successful Stage3 grasps and the old Stage4 palm-only objective. The original RTX 4070 experiment remains unchanged. The new experiment runs on the RTX 4090 alongside the existing inference service.

At original U2200, fixed held-out skill evaluation scored Stage1 **491/512**, Stage2 **493/512**, Stage3 **512/512**, and Stage4 **500/512**. The Stage4 result contained 244/256 generated holding starts and 256/256 original probe terminals. In the separate U2000 uninterrupted-chain evaluation, 249/256 scenes completed all three preceding skills but **0/249 completed holding**. The fixed skill holdout did not cover the evolving online terminal distribution.

A native U2200 replay on 256 online Stage3 terminals scored **0/256**, even with deterministic mean actions. Replacing the palm condition alone still scored 0/256. The old holding action caused about **0.58 m/s** box speed in the first control step, then roughly **16.4 cm** displacement, tilt violations and loss of left-side contact. Both generated starts and frozen original-probe terminals passed 256/256 in the same replay. This is distribution and action-initialization mismatch as well as sensitivity to exploration noise.

## Initial states and initialization

[`SideMoveJointSideHold-v2.pt`](../../../../assets/reset_banks/SideMoveJointSideHold-v2.pt) preserves the first three seed banks and replaces Stage4 with **6,144 measured current-joint-policy Stage3 terminals plus 2,048 measured original-probe Stage3 terminals**. There are no generated airborne holding poses in the new Stage4 training bank. All joint positions, joint velocities, motor targets, object/table states and DR values are copied unchanged. Its 512 holding holdouts use separate current-policy ring indices. The receipt records exact source indices and checksums.

The initial Stage4 motor-target bias is a measured training-terminal medoid, not a residual controller or per-environment action copy. Its MLP weights and Critic start fresh. Explicit `--fork-from` retains Stage1–3 Actors, Critics, private Adam states, normalization, annealing counters and reset-bank history from the original joint checkpoint. The fork starts a new iteration counter and records this initialization in `migration.json` and `fresh-start-proof.json`. No probe action supervision or BC is used. There are still **165 observations including the four-stage one-hot and 26 absolute joint targets**.

## Holding contract

Both hands need **real palm-plus-thumb side-wall support** exceeding 1.5% of object weight per hand. Long fingers retain the original underside requirements: more than 7% of weight per hand, more than 60% combined, and at least one of the four long fingers on each hand; thumbs cannot count as long-finger underside support.

Holding lasts **3 real seconds**, represented by 150 control samples. At least **143/150** must satisfy the complete contact and low-speed gate, the final frame must satisfy it, and no invalid contact/speed run may exceed **5 samples / 100 ms**. Any hard airborne, collision or pose violation erases the window; a longer contact gap also erases it. This tolerates small contact chatter, not a shorter hold or a partially supported final state.

| Quantity | Original Stage4 | v2 |
| --- | ---: | ---: |
| Contact on each side | Actual base palm | Actual palm plus thumb-side load |
| XY distance from entry | <12 cm | <18 cm |
| Height error from entry | <10 cm | <12 cm |
| Tilt / yaw error | <.35 / .60 rad | <.40 / .70 rad |
| Low-speed / spin gate | <.08 m/s / .50 rad/s | <.12 m/s / .80 rad/s |
| Hard instantaneous speed / spin | Episode failure limits only | Window reset at .35 m/s / 2 rad/s |
| Airborne clearance / table load | >35 mm / <5% weight | Same, continuously |
| Body/arm/hand-table limits | 2 N / 2 N / 3 N total | Same, continuously |

## Fixed rewards and exploration

The holding reward has three bounded components: **.050 entry-pose retention**, **.050 bilateral underside/side support**, and **.050 stable supported retention**. Both grasp and stability use the weaker hand. Side force saturates at a modest weight-relative target, so stronger clamping does not earn unbounded reward. The old mandatory palm-approach and thumb-unloading costs are removed from Stage4. The reward preserves entry position/height instead of seeking a separate generated holding posture or a 90 mm clearance optimum. Terminal +40, timeout/failure −3, time −.006 and weak legal-target/realized-velocity costs remain.

Stage4 arm exploration uses a **4 mm nominal** contact-point budget with the actual arm Jacobian and 135 mm finger lever. The existing 5 mrad per-joint floor gives **4.88 mm left / 5.32 mm right** RMS in the ready-pose linearization; stable bilateral support halves those values. Exact initial angular deviations are recorded in the manifest. Initial hand standard deviations are [.008, .020, .020, .020, .020, .020] radians per hand. Actual bilateral underside/side support gradually reduces sampled noise by up to half; it never removes exploration. This state-dependent factor is stored in PPO likelihoods and reproduced by noisy evaluation. The smaller noise uses a private Stage4 Actor learning rate of 1e−5 with a 5e−7 trust-region retry floor. The other three learners keep their original schedules.

## Training and evaluation

From the repository root, using the Isaac Lab Python interpreter:

```bash
# Rebuild from the immutable original joint checkpoint.
python scripts/side_move/build_joint_sidehold_bank.py \
  --checkpoint /path/to/original/model-2200.pt \
  --output assets/reset_banks/SideMoveJointSideHold-v2.pt

python scripts/side_move/joint.py check --headless \
  --config configs/SideMoveJointSideHold.json --num-envs 64 \
  --output outputs/sidemove/joint-sidehold/check

# New experiment: Stage1–3 transferred, Stage4 fresh.
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointSideHold.json --num-envs 4096 \
  --fork-from /path/to/original/model-2200.pt \
  --output outputs/sidemove/joint-sidehold/train

# Resume v2 only, including its own private optimizers and reset history.
python scripts/side_move/joint.py train --headless \
  --config configs/SideMoveJointSideHold.json \
  --checkpoint outputs/sidemove/joint-sidehold/train/latest.pt \
  --output outputs/sidemove/joint-sidehold/train
```

Every 100 updates evaluates **identical held-out starts with mean actions and training Gaussian noise**, and an uninterrupted full chain. `eval-noisy-N.json` is separate from `eval-N.json`; neither may be substituted for the other. Training success is additionally separated into generated seeds, predecessor seeds, online predecessor-bank resets and direct physical handoffs. TensorBoard records these cohorts and deterministic/noisy evaluation separately. Evaluation saves/restores the full holding-window state, physical state and RNG and performs no object assistance.

The 4090 deployment uses an isolated source snapshot, run directory and user service. It runs at low CPU scheduling priority and stops its own learner if free GPU memory falls below 6 GiB. It does not stop the existing inference service or the 4070 baseline.

CPU and native validation receipts distinguish untrained holding feasibility from learned-policy and full-chain results. A high success rate from the measured initialization alone is not evidence that a new complete chain has been trained.

## Local verification before deployment

**91 CPU tests passed**, including the 3-second window, the 95% valid-sample rule, hard reset conditions, partial resets, exact Stage1–3 transfer, private optimizer isolation and Stage4 freshness. A 4,096-environment native run completed three PPO updates / 786,432 new transitions. Stage4 accepted 130 Actor steps in its third update; the smaller-noise policy is not stalled by the trust-region floor.

On 512 distinct current-policy terminal holdouts, the **untrained** medoid-biased holding network passed 461/512 mean-action episodes and 435/512 noisy episodes under the final contract. Captured constant-target replay passed 486/512 as a feasibility control; those control actions never enter PPO. This shows that much of the correction is the initial-state/action prior and task definition, not learning a new lift maneuver.

After the three local PPO updates, matched held-out holding evaluation passed **451/512 mean-action** and **416/512 noisy** episodes. A separate full-chain evaluation passed **249/256 (97.3%)**, with all 249 completing every stage without reset or object assistance. These are local short-run results under the v2 holding definition, using transferred Stage1–3 learners; they are not from-scratch four-stage learning or final 4090 results. The [validation receipt](../../../../reports/SideMoveJointSideHold-v2-validation.json) records both successes and limitations. The [original training trends](../../../../reports/SideMoveJointSideHold-v2-trends.png) distinguish fixed test-bank success from evolving online terminal states.

## Formal RTX 4090 launch

The isolated user unit is `ar5-sidemove-joint-sidehold-20261111-v2.service`; the run root is `/home/xb/dexlab-ar5-experiments/sidemove-joint-sidehold-20261111-v2`. Source commit `edd67bb2b437e03457d18ac2d6f007e4b3a1c81a`, all 60 source fingerprints, the robot USD, bank and parent checkpoint were verified before launch. The original 4070 source fingerprint remains unchanged and its learner remains active. The pre-existing inference process retains PID 3041192 and its original start time.

At the recorded U7 startup snapshot, the new run had collected 1,835,008 transitions, used about 6.5 GiB for its process and left about 17 GiB GPU memory free. Early Stage4 training success was 87.6% overall, including 94.2% on direct physical handoffs. These are early rolling training statistics, not a final 4090 evaluation. The [startup receipt](../../../../reports/SideMoveJointSideHold-v2-startup.json) records initialization, resource use and both preserved processes.

## SSH logout persistence and U49 recovery

The initial deployment missed **user lingering**. At 10:20:28 on 2026-11-11 the last SSH session disconnected; at 10:20:39 logind stopped the entire `xb` user manager because `Linger=no`. The transient training unit received SIGTERM and saved a complete U49 checkpoint normally. This was a deployment error, not a PPO crash, GPU-memory failure or completed training budget.

Recovery enables `loginctl enable-linger xb` and installs a persistent unit under `~/.config/systemd/user`, enabled for `default.target`. The [unit](deployment/ar5-sidemove-joint-sidehold-20261111-v2.service) uses `Restart=on-failure` and the [resume worker](deployment/worker-resume.sh) loads `training/latest.pt`; it does not rerun `--fork-from` or reinitialize Stage4. The U49 checkpoint and original metadata are archived before recovery. The inference process and 4070 learner remain untouched. These files document this host's paths; adjust them when deploying elsewhere.

A real logout test closed the sole SSH control connection, waited 20 seconds, then reconnected. The user-manager PID, training PID and invocation ID were unchanged; training advanced **U53 → U55** with zero service restarts. This validates the previously failing condition. The [recovery receipt](../../../../reports/SideMoveJointSideHold-v2-recovery.json) records the checkpoint checksum, persistence settings and before/after state. Training counters and optimizers resume; ongoing simulator episodes reset normally, and the existing per-process full-chain counters begin anew after restart.

```bash
loginctl enable-linger xb
systemctl --user daemon-reload
systemctl --user enable --now ar5-sidemove-joint-sidehold-20261111-v2.service
systemctl --user status ar5-sidemove-joint-sidehold-20261111-v2.service
```

## Random-initialization reproduction

The [separate RTX 4070 experiment](RandomInitialization/README.md) uses the same numerical configuration with all four Actors/Critics and eight optimizers initialized afresh. It retains only the physical reset-state and ready-pose priors, and verifies the U0 parameters against independently seeded networks. The 4090 warm-start experiment continues separately.
