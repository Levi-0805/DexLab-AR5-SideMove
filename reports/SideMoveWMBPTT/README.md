# SideMove Push and Open on original native fixtures

On November 18 we replayed frozen actors on the original SideHold-v2 holdout. Each policy received the same 512 Push and 512 Open fixtures in a fresh Isaac process on the RTX 5060 Ti. The replay starts at the normal stage entry, disables action noise, records the physical outcomes before handoff, and ends each candidate on its first success, failure or timeout. The fixture bytes and restored physics hashes match across runs. No object writes occurred during rollout. The PPO U3800 replay measures what a successful trajectory does on these same starts. The separate historical timeline supplies the training-budget comparison.

The subsequent RTX 4090 experiment measured the contact-replay repair on paired native fixtures, including both signs of each BPTT update. [November 19 repair results](CONTACT_REPAIR.md)

## Native failure on identical starts

| Frozen actors | Median peak forward motion | Entered Push edge band | At edge with right support | Completed Push | Open latch set | Left support after latch | Completed Open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared U3100 | 1.2 mm | 0 | 0 | 0 | 59 | 0 | 0 |
| Full-private U3595 | 128.3 mm | 0 | 0 | 0 | 0 | 0 | 0 |
| Parameter-matched private U2642 | 329.4 mm | 350 | 0 | 0 | 0 | 0 | 0 |
| Mature PPO U3800 | 321.6 mm | 509 | 509 | 509 | 512 | 512 | 512 |

Every count is out of 512 independent stage starts. Peak forward motion is measured from the randomized initial position. The edge band is defined relative to the table. The matched private actors had right-hand contact at some point on 498 trajectories, but on zero of the 350 edge entries did the right fingers bear the required load. In the shared model's 59 genuinely opened episodes, the right hand supported the box after opening on all 59 and the left hand reached the support threshold on zero. The shared Open actor hit the physical failure predicate on 493 starts, including 465 excessive tilts above 0.55 radians. The other 19 timed out. [Per-policy native predicates, checkpoint hashes and training counters](measurements.json)

## Training exposure

| Old pure BPTT configuration | Last update | Real transitions (all skills) | Push episodes / wins | Open episodes / wins | Accepted Push / Open actor updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared, stage-balanced | 3100 | 101,580,800 | 116,702 / 0 | 120,238 / 0 | 2970 / 3032 |
| Four private, full width | 3595 | 117,800,960 | 127,939 / 0 | 137,599 / 0 | 3463 / 3454 |
| Four private, matched total parameters | 2642 | 86,573,056 | 87,326 / 0 | 87,010 / 0 | 2505 / 2552 |

In the final 100 shared-model updates, both early actors applied 100/100 proposed steps. Their median actor-gradient norms were 0.229 for Push and 0.169 for Open. The old readiness gate checked prediction loss, dense reward RMSE and position error. It did not measure the effect of an actor update in native physics. The bank tracks episode outcomes. The policy counters count accepted Adam steps through the world model. At all three endpoints the value updates for Push and Open sampled zero successes in the last 100 iterations. The original PPO measured Open 471/512 at 52,428,800 real transitions. Push was 0/512 through 367,001,600 and first measured 75/512 at 393,216,000. The three old model-based runs reached 22–30% of the latter budget. Each old world-model update collected 32,768 transitions and each original PPO update collected 262,144. [PPO timeline](../SideMoveWorldModels-Long/ppo-reference/ppo-timeline.csv)

The original and compact PPO input controls both used 52,428,800 samples and a 165-input critic. At that point their native Open scores were 490/512 and 495/512 respectively. This supports retaining the compact actor in the replacement experiment. The separate 4090 hybrid used PPO for Open and reached 509/512 at U200. Its learner stopped at U248 with 65,011,712 real transitions.

## Reward and direction checks

The old model learned a scalar dense reward and contact events. Both early-stage actors imagined eight 20-ms steps and drew initial states only from deterministic worlds. Native success needs 15 consecutive eligible controls for each stage. The critic can propagate reward beyond eight steps, but the actors never generated a positive terminal example for these skills in the old training runs. The replay locates the missed contacts and the stage where they occur. The relative causal contributions of horizon, exploration and model derivatives require separate ablations.

On real held-out post-states the replacement physical dense reward matched native Push to RMSE 0.00001418 across 6,400 transitions and Open to 0.00014745 across 6,656. Its Open latch matched every held-out label. State and action derivatives were finite. This checks the reward readout on true states. A separate eight-step native action-direction experiment found positive-minus-zero Open dense return +0.00792 on 94 eligible starts with paired 95% interval [0.00328, 0.01308]. Positive-minus-equal-norm-random averaged +0.00351 with interval [−0.00061, 0.00757]. This test measures local action directions. [Qualification data](../SideMoveJointPPORepair/qualification.json)

## Replacement run on the RTX 4090

The four actors, four native value functions and single stage-balanced world model started with empty optimizers. The U100 original-fixture evaluation at 13,107,200 real transitions scored Push 0/512, Open 0/512, Lift 0/512, Hold 448/512 and full chain 0/256. At U130 the learner had collected 17,039,360 transitions with zero invalid rows. Accepted BPTT steps were 110, 122, 66 and 122. The world model completed 2,080 fits and no PPO updates ran. The readiness gate temporarily withheld the Lift update at U130. Its normalized one-step state loss was 6.10 against a limit of 2.0. The report measures a single seed and supplies no time-to-success speedup yet. [Startup proof and native measurements](measurements.json)

## Reproduce the native replay

```bash
python scripts/side_move/diagnose_push_open.py --headless --checkpoint "$CHECKPOINT" \
  --output "$RUN/push-open-replay.json"
```

Invoke once per policy in a fresh process. [Four-actor training recipe](../../tasks/SideMove/JointTraining/SuperMimic/README.md)
