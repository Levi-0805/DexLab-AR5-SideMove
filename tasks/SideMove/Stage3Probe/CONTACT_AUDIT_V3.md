# V3 contact acquisition audit

The V3 policy still learns lift motion, but bilateral palm acquisition is stalled. Waiting for more updates is not an established remedy. Native local replay identifies loaded thumbs between the palm and box; increasing inward arm commands increases thumb force without producing palm contact. The [measurement receipt](../../../reports/SideMoveStage3ProbeV3-contact-audit.json) and [figure](../../../reports/figures/SideMoveStage3ProbeV3-contact-audit.png) preserve the evidence.

This audit changes no training rewards, resets or active remote training source. All starts remain unmodified, certified Stage2 U200 endpoints. The temporary collision-filter experiment below is an invalid-task diagnostic, never a training modification or successful grasp demonstration.

## Training and evaluation

At the captured U408 / 53,477,376-sample training state, palm loads are 0/0 N. KL is .00850 and critic explained variance .9856, with finite losses. These numerical measures do not establish task progress.

The separate U400 evaluation covers all 2,048 held-out Stage2 endpoints exactly once: 427 episodes become airborne, but complete success and both per-hand palm-event counts remain zero. The airborne diagnostic only checks whole-box clearance and table unloading; it omits the complete grasp, height-gain and dwell requirements.

U201–250 and U251–300 both have zero palm force in every update's logged final rollout state. Clearance and underside loads improve. These update logs sample one final rollout state per update and do not inspect every stochastic control frame. The replay below supplies complete per-control-step contact records for its own 128 deterministic episodes.

## Native U300 policy replay

The frozen checkpoint SHA-256 is `b96e32b1966e6c345fe93b4b4b87d4695c25b919a463589778e560ca426191a1`. Native physics runs 128 independent held-out starts for eight seconds, with mean policy actions and no autoreset or object assistance. All box pose, velocity and external-force setters are trapped after initial restoration.

During seconds 4–8:

| Measurement | Left | Right |
| --- | ---: | ---: |
| Actual palm side-wall force | 0 N | 0 N |
| Maximum raw palm-body force over the entire replay | 0 N | 0 N |
| Thumb side-wall force, mean | 50.21 N | 47.39 N |
| Long-finger underside force, mean | 4.48 N | 15.44 N |
| Palm guide-point gap, mean | 4.52 mm | 3.05 mm |
| Wrist minimum margin, mean | .395 rad | .243 rad |

The zero is already present in the raw body-force matrix, before palm side-wall gating. Left thumb `Link13` contributes approximately 44.02 N and `Link1` 6.19 N. Right `Link13` contributes 34.46 N and `Link1` 12.77 N. The contact is not being carried by the base palm.

Mean actual box height gain is 28.2 mm, below the required 65 mm. Mean whole-box clearance is 4.29 mm, below the required 35 mm. Complete successes are 0/128. The current box translation and rotation are used for both hand geometry and contact classification.

A separate one-environment rendered replay saves synchronized robot, right-hand and left-hand views. Its state is advanced only by policy motor commands. The local video is `sidemove-stage3-v3-contact-audit-20261110/video/policy-u300.mp4` under the experiment root.

## Matched contact interventions

Thirty-two identical late policy states at t = 6 s are restored, including joint velocities, target positions, box/table/DR state and original episode references. Fixed targets are then held for 1.5 s. Means below cover .8–1.5 s. The matched control and thumb-filter condition both disable physics replication, ruling out that cloning difference as the explanation.

| Intervention | Palm L/R | Thumb side L/R |
| --- | --- | --- |
| Same motor targets, all native collisions, matched control | 0 / 0 N | 51.66 / 48.65 N |
| Same targets, temporarily ignore thumb–box collisions | 27.43 / .59 N | 0 / 0 N |
| Native collisions, smooth additional 10 mm inward command | 0 / 0 N | 63.40 / 62.72 N |

Filtering uses USD collision pairs only; no object forces or trajectories are injected. Zero measured thumb force verifies the filtered contacts are absent. Left-palm force above .1 N appears in 32/32 filtered trials; right-palm force appears in 11/32. This establishes thumb obstruction as a causal factor. The weak residual right-palm contact and loss of left underside support mean the filter experiment does not demonstrate a valid two-hand grasp or complete physical transition.

The target arm FK already requests guide-point positions approximately 49/73 mm inside the box side plane in the native fixed-target control, while actual guide points remain outside. These are geometric guide points, not collision-surface clearances. Together with the intervention, they show that simply requesting more inward motion mainly loads the blocking contacts.

An additional native motor grid crosses thumb `Joint0` targets `[0,.15,.35,.65,.95,1.25]` rad with `Joint1` targets `[0,.30,.60,.872665]` rad. All 24 groups reuse the same eight late states, retain native collisions and execute smooth target changes over .6 s followed by holding to 4 s. None acquires bilateral palms. Increasing a thumb target at the already loaded posture is insufficient. This limited search does not prove every unloading/reorientation path impossible.

## Why the reward can improve without palm acquisition

The current thumb reward uses the origins of distal `Link13`/`Link14` against a nominal palm plane, with a fixed 8 mm radius allowance. It does not measure the complete thumb collision geometry or the loaded thumb contacts. Its late score is approximately .451 despite roughly 50 N of thumb side force on each side. Improving this proxy therefore does not certify physical thumb clearance.

The approach cost falls to approximately .00111 per step as guide points approach the side planes. At the same time, grasp income is approximately .03282 and object income .00802 without either palm. Ordinary nonterminal frames earn approximately .03372 after the approach and time costs. The bilateral-palm and stable bonuses remain zero, providing no varying direct contact signal at these states. Wrist and velocity penalties are negligible in this replay; excessive velocity regularization is not the observed cause.

The next fixed recipe should first validate a native transition that unloads obstructing thumb contact, clears the actual thumb geometry and then acquires both real palms while retaining long-finger support. Current-box geometry remains appropriate. A physical collision-free transition must be demonstrated before describing this as only a reward-weight problem. This audit does not replace the bank with preclamped or shifted starts, change success thresholds, disable collisions in training, or restart PPO.

## Reproduce the diagnosis

Use the configured Isaac Lab interpreter and retain the original training bank for action calibration:

```bash
python scripts/side_move/replay_stage3_v3.py --headless \
  --checkpoint /path/to/model-300.pt \
  --bank /path/to/train/stage3-bank.pt \
  --eval-bank /path/to/holdout/stage3-bank.pt \
  --num-envs 128 --steps 400 --output outputs/sidemove/stage3-contact/baseline

python scripts/side_move/replay_stage3_v3.py --headless --video \
  --checkpoint /path/to/model-300.pt \
  --bank /path/to/train/stage3-bank.pt \
  --eval-bank /path/to/holdout/stage3-bank.pt \
  --num-envs 1 --steps 400 --output outputs/sidemove/stage3-contact/video

# Diagnostic only. Add --ignore-thumb both to compare temporary thumb filtering.
python scripts/side_move/replay_stage3_v3.py --headless --independent-physics \
  --checkpoint /path/to/model-300.pt \
  --bank /path/to/train/stage3-bank.pt \
  --eval-bank /path/to/holdout/stage3-bank.pt \
  --start-state outputs/sidemove/stage3-contact/baseline/late-state.pt \
  --num-envs 32 --steps 75 --output outputs/sidemove/stage3-contact/control
```

Per-frame forces, motor targets, joint positions, guide-point geometry and native contact points are saved locally. The exported diagnostic script also passes a native five-step smoke replay after removing an unused collision-mesh sampler. The reported distances are explicitly guide-point measurements.
