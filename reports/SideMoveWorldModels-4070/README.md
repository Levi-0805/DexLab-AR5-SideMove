# World-model sharing experiment on the 4070 Ti SUPER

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

![Prediction and native direction comparison](world-model-comparison.png)

Run `python reports/SideMoveWorldModels-4070/plot_results.py` to regenerate PNG/SVG.

## Online pilot

The native 256-world integration check passed: all four Actors updated through
their own model, all values finite, native handoffs and partial resets audited.
The CPU suite passes 113 tests, including model/statistics/Adam isolation and
checkpoint restoration. The pilot worker runs **private first, shared second**
on the same GPU, from identical fresh initial policies, for 200 updates each.
Both use 4096 worlds and the same configuration except `wm_scope`.

This is an early-learning pilot with one paired seed. It is not evidence of
beating PPO's time to full-chain success. Final native success and timing results
are recorded in `online/pilot-report.json` when both arms finish.

The old R3 run stopped normally at U1800; its final scalar/native reports are
preserved in `r3-final/` and its checkpoints/source remain in the original run.
