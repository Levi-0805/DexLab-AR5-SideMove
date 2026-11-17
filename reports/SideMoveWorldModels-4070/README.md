# World-model sharing experiment on the 4070 Ti SUPER

**Interpretation update:** U200 is an early pilot, not a convergence verdict.
The original PPO's slow Push/Receive breakthrough occurred around ten hours;
WM U200 has only the real samples of PPO U25. The three configurations are now
in [long continuation on both GPUs](../SideMoveWorldModels-Long/README.md).

Implementation/protocol:
[WORLD_MODEL_STUDY.md](../../tasks/SideMove/JointTraining/SuperMimic/WORLD_MODEL_STUDY.md).
The model/learner implementation is commit `c57499d` on `super`. The source,
configuration, reset-bank and collector checkpoint hashes are archived in the
manifests. Raw datasets and checkpoints remain under
`/home/d123/dexlab-ar5-experiments/wm-study-20261117` on the server.

## Completed fixed-data study

All models use the **same 131,072 native transitions**, common frozen R3 U1800
policy/critic, train/held-out fixture split, and 1,024 total fitting batches.
Three model-fitting seeds are used; these are not three online RL seeds.

| Model | Parameters | Push position RMSE | Open/Insert | Lift | Hold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared, balanced | 2.69M | 3.41 mm | 1.92 mm | 2.57 mm | 0.56 mm |
| Four private, full | 10.77M | 2.93 mm | 1.18 mm | 2.51 mm | 0.39 mm |
| Four private, approximately matched | 2.74M | 3.27 mm | 1.42 mm | 2.82 mm | 0.47 mm |

These are mean coordinate RMSE over an eight-step rollout, averaged over seeds.
Full private improves some physical predictions, but Holding's dense-reward
RMSE increases from .0200 to .0262. Per-scope normalized losses have different
scales and should not be read as absolute cross-scope accuracy comparisons.
Fitting takes about 40.5–40.6 seconds per condition/seed at the same total batch
budget, excluding setup/normalizer initialization. Read per-seed values and
across-seed SD in `fit-summary.json`.

The shared task-loss gradient cosine snapshots are mostly weakly positive.
There are small negative pairs in two seeds; these single-window snapshots do
not establish severe or persistent destructive task interference.

## Native checks of update directions

The parallel-clone probe found large warmup divergences in Push and Lift, so
those FD comparisons are ineligible. This rejected control is retained in
`probe/gradient-report.json` rather than used as evidence of model bias.

The revised fresh-process probe matches **all 512 initial states** in every
condition. Two independent zero-bias runs have identical states and returns.
For every fitted model, native simulations test positive/negative local bias
steps at .15 calibrated action-standard-deviation RMS. There are two random
direction controls and 128 unique held-out starts per skill.

| Model | Native Open/Insert dense return change, mean over fitting seeds |
| --- | ---: |
| Shared, balanced | +0.000710 |
| Four private, full | -0.000753 |
| Four private, approximately matched | -0.001626 |

Each shared seed has a positive change; each private seed has a negative change.
This counterexample shows why reduced prediction error alone is insufficient
to choose private models. It measures an eight-step local action-bias change,
not the exact Actor Adam step or long-horizon success. The full bootstrapped
objective can move differently from actual dense reward, so both are archived
separately in `fresh/fresh-direction-report.json`, including paired intervals.
This is not a proof that private dynamics have worse Jacobians: reward/event
heads, normalization and the common critic all influence the suggested step.
All these directions are tested around one frozen R3 policy distribution;
fresh-policy learning is assessed by the separate online comparison.
Several per-seed intervals include zero. These mean-direction patterns are not
a claim of a statistically conclusive general ranking between architectures.

![Prediction and native direction comparison](world-model-comparison.png)

Run `python reports/SideMoveWorldModels-4070/plot_results.py` to regenerate PNG/SVG.

## Online pilot

The native 256-world integration check passed: all four Actors updated through
their own model, all values finite, native handoffs and partial resets audited.
The CPU suite passes 113 tests, including model/statistics/Adam isolation and
checkpoint restoration. Both online pilots completed normally: **private first,
shared second**, 4096 worlds and 200 updates each, on the same GPU.

`online/initialization-proof.json` passes every check: policy/critic/normalizer
initialization, model initialization, empty optimizers, RNG/bank-generator state,
source hashes and reset-bank hash are identical. Configuration differs only in
`wm_scope`. Both collect 6,553,600 training transitions and fit 3,200 batches
total, 800 per skill. No nonfinite transitions or restarts occurred.

| U200 in-process native validation | Four private | Shared, balanced |
| --- | ---: | ---: |
| Push/Receive | 0/512 | 0/512 |
| Open/Insert | 0/512 | 0/512 |
| Lift | 0/512 | 0/512 |
| Hold | 453/512 | 461/512 |
| Full chain | 0/256 | 0/256 |
| Whole process, including simulator startup | 22.50 min | 22.38 min |
| Learner elapsed, including warmup/saving/validation | 22.05 min | 21.94 min |
| Median iteration after warmup | 3.676 s | 3.635 s |
| Median native collection | 2.548 s | 2.572 s |
| Median model fitting/validation | 0.830 s | 0.787 s |
| Median policy/value optimization | 0.317 s | 0.300 s |

The timing difference is about half a percent in one sequential pair, not a
reproducible speed advantage. The native sampler accounts for most iteration
time. It uses the same eight-step horizon in both arms; these iterations cannot
be compared directly with PPO's 64-step iterations.

Accepted Actor updates by skill are `[135,126,113,136]` for private and
`[114,134,100,136]` for shared. Readiness gates pause some skills, and drift guards
reject a few steps; the complete counts/rates and component timings are retained
in `online/pilot-report.json` and the per-update JSONL files. In particular,
shared Lift ends with normalized one-step loss 42.73 and is paused, while private
Open/Insert ends at 2.42 and is paused. These normalized errors use different
scope statistics and are readiness diagnostics, not raw cross-scope accuracy.
Finite tensors do not establish that model fitting or policy learning is healthy.

Frozen final policies are additionally validated in fresh simulator processes,
separately for skill starts and uninterrupted chains. Only policy bundles load;
physical/task input hashes before the first action are compared across arms.
The reports are archived in `fresh-validation/`.

| Fresh-process validation of U200 policies | Four private | Shared, balanced |
| --- | ---: | ---: |
| Push/Receive | 0/512 | 0/512 |
| Open/Insert | 0/512 | 0/512 |
| Lift | 0/512 | 0/512 |
| Hold | 452/512 (88.28%) | 456/512 (89.06%) |
| Full chain | 0/256 | 0/256 |

All physical/process/context/reference input hashes match across arms for both
validation kinds. Every runtime source fingerprint matches its checkpoint;
there are zero object-write attempts and zero packed-state restoration error.
Both U200 training pilots and their fresh validations ended normally. Their
ongoing long continuation is tracked separately. `initial.pt`, `latest.pt`, `best.pt`, fitted offline models,
raw native direction probes and the fixed dataset remain on the server.

This is an early-learning pilot with **one paired online seed**, not a full
convergence experiment. It does not demonstrate improved full-chain learning or
a faster alternative to the original PPO run. Splitting models improves some
predictions but does not automatically repair exploration, reward/event
derivatives or critic-guided updates.

The old R3 run stopped normally at U1800; its final scalar/native reports are
preserved in `r3-final/` and its checkpoints/source remain in the original run.
