# PPO Ultra with Push world-model gradients

The RTX 4090 experiment compares plain PPO Ultra with a six-step Push/Receive BPTT update. Both arms start from scratch with the same physical curriculum, 4,096 environments, seed, PPO updates and 165-input policies. The bounded experiment stopped at U248 and is reproducible with `ppo-ultra-bptt-bounded`. The [four-actor WM+BPTT experiment](README.md) runs on the 4090. The earlier `ppo-ultra-bptt` preset reproduces the superiority screen described below.

```bash
python scripts/side_move/joint.py train --task ppo-ultra-bptt-bounded --headless --output outputs/sidemove/ultra-bounded
python scripts/side_move/evaluate_ppo_queue.py --run outputs/sidemove/ultra-bounded
```

Run the second command from the evaluation GPU with access to the training directory. For the control, run the same commands with `--task ppo-ultra` and a new output directory. Evaluation consumes the same frozen native starts. The primary endpoint is learner wall time and actual transitions to the first deterministic full-chain score of at least 99% on 256 starts. Also compare time to first successful Push and scores at equal transitions. A 24-update timing pilot measures the per-update overhead on the same device. The treatment exports an extra snapshot at that update.

## Training

A Push-specific residual model learns the changing coordinates of the native observation and both contact-point speeds from consecutive on-policy transitions. It receives the executed joint command through the servo error and the measured object weight. Table and stage-entry coordinates stay fixed in imagination, with exact updates for commanded targets, time and process latches. Training draws three-step windows and excludes every boundary and the final rollout row without a successor. The model fits for 24 minibatches of 512 windows per PPO update.

Every second update after warmup, the current Push actor is unrolled through six differentiable control steps (120 ms). The objective sums the native nonterminal R7 reward, including pose, left push, right underside support, stable endpoint, collision, velocity and command-limit terms. Model parameters are frozen during BPTT. Native PhysX supplies all PPO rewards, terminal bonuses, dwell and full-chain outcomes.

One fifth of world indices supply validation data only for the auxiliary procedure. PPO still uses its usual rollout. A proposal requires lower six-step prediction error than constant-state prediction and observed nonterminal reward reconstruction MAE below 0.002. The actor direction is scaled to a target incremental Gaussian KL of 0.002 on model-training worlds. In the superiority-screened arm, on separate validation worlds its clipped native GAE surrogate must improve over the post-PPO actor and a comparable-KL random direction, with both world-clustered 1.96-standard-error lower bounds above zero. The old-behavior and incremental KL ceilings are 0.05 and 0.004. A rejected proposal restores the actor exactly. This surrogate screens a local direction on training data. Independent skill and chain evaluations measure policy performance.

`status.json` and `metrics.jsonl` include a `push_bptt` object with windows, predictive loss, persistence loss, native reward reconstruction, cumulative trials and accepted updates. Trial records also include both lower bounds, the incremental KLs and the behavior KL. The full training checkpoint stores the auxiliary model, optimizer, private random generator and counters. The evaluator uses only the four PPO policies.

[Model and gate settings](../../../../configs/SideMovePushBPTT.json) · [PPO Ultra recipe](../PPOUltra/README.md)

Once both arms have metrics and initialization receipts, the following command checks baseline configuration, starting-policy hashes, GPU, bank, evaluation seeds and sample counts. It publishes a time ratio for each milestone when both arms have reached it.

```bash
python scripts/side_move/compare_ppo_ultra.py --control outputs/sidemove/ultra-control --bptt outputs/sidemove/ultra-bounded --output comparison.json
```

## RTX 4090 paired startup

On November 18 the PPO control and the BPTT run each collected 6,291,456 native transitions through update 24. The control took 368.27 learner seconds and the BPTT run took 370.04 seconds, a 0.48% increase in this single timed pair. The four initial policy hashes also matched the 4070 Ti SUPER reference. On the 4090 the first native rollout produced the same stage sample counts and reward means across both arms.

After 576 model optimizer steps, the six-control validation loss was 0.193 against 0.638 for a constant-state prediction. All 11 proposed actor steps through U24 fell short of the native acceptance criteria. All 92 policy-bundle tensors across the four skills were bit-identical between the two snapshots. [Measured U24 tensor and gate results](../../../../reports/SideMovePPOUltra4090/paired-u24.json)

## Bounded BPTT treatment on the 4090

Through U100 the superiority-screened arm fitted the model 2,400 times and accepted zero of 49 proposed actor updates. Its U100 checkpoint represents 26,214,400 native transitions. This screened pilot saved its final checkpoint at U122, with 60 proposals and zero applied. A second cold-start treatment measures the effect of using the model gradient under a smaller trust region.

The model, six-step analytic return, seed and native PPO recipe are identical. The trial targets incremental KL 0.0005 per proposal and limits the measured increment to 0.001. The absolute behavior KL ceiling stays at 0.05. Model validation, world separation and matched-scale random diagnostics also apply. The trial vetoes an update when the upper end of the world-clustered interval for its native surrogate difference against PPO is below zero. Each record includes both bounds, acceptance mode, and whether the stricter superiority criterion would also have passed. A confidence interval spanning zero represents uncertainty. Independent frozen skill and chain scores determine whether this experimental treatment accelerates learning.

The 4090 continues training the bounded BPTT arm, and the 5060 Ti evaluates its frozen policies. The scheduled full pure PPO control was canceled before launch. The completed U24 pilot provides the same-GPU PPO comparison. The separate 4070 Ti SUPER PPO run stopped at U1025 with 268,697,600 native transitions and a verified learner checkpoint.

At U24, 7 of the bounded arm's first 11 actor proposals were applied. Both arms had collected 6,291,456 native transitions. Learner elapsed time was 367.94 seconds for bounded BPTT and 368.27 seconds for PPO Ultra. The corresponding median update times were 15.33 and 15.14 seconds. Independent deterministic evaluation on the 5060 Ti gave mean maximum Push progress of 0.09692 and 0.09200 respectively. Both scored 0/512 Push, 0/512 Open, 0/512 Lift, 452/512 Hold and 0/256 full chains. The early progress difference is 0.49 percentage points in one paired seed. Time to a successful chain remains the longitudinal endpoint. [Frozen policy, timing and native score receipt](../../../../reports/SideMovePPOUltra4090/bounded-u24.json)
