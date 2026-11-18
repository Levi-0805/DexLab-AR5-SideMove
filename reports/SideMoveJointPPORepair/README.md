# SideMove joint training on the 4070 Ti SUPER

The November 18 experiment trains four random-initialized native PPO policies on SideHold-v2. The historical U3800 PPO policy supplies physical Push/Receive training snapshots. All original held-out skill fixtures and full-chain starting conditions remain the evaluation targets. Charge bank construction and any previous teacher training separately when comparing cold-start and amortized compute.

## Main training

Generate distinct states of left contact, approach to the table edge and receiver support from successful trajectories in the original **training split**. Save native joint/object/table state, actuation target, randomization, stage-entry references, contact latches, elapsed steps and dwell. The run's bank has 2,041 successful trajectories out of 2,048, with one snapshot per family per success. A fresh Push reset selects these snapshots with probability 0.4. Curriculum starts are reported by family and excluded from original-start chain counts, original reset difficulty and seed-slot statistics. Real handoffs use the simulator's existing physics.

```bash
python scripts/side_move/collect_push_curriculum.py --headless --num-envs 2048 \
  --bank assets/reset_banks/SideMoveJointSideHold-v2.pt --checkpoint "$HISTORICAL_PPO" \
  --output "$RUN/push-starts.pt"
python scripts/side_move/joint.py train --headless --num-envs 4096 \
  --config configs/SideMoveJointPPOCurriculum.json --push-starts "$RUN/push-starts.pt" \
  --output "$RUN/training"
```

The 4070 exports an immutable policy snapshot at update 1 and every 100 updates. The local 5060 Ti consumes them with `scripts/side_move/service_ppo_evaluations.py` using `--local`, `--remote` (the remote training output), `--python` (the local Isaac interpreter), `--server-config` and `--unit` (the remote learner). It writes deterministic and noisy skill scores, plus the deterministic 256-start full chain, in `external-evaluations`. The service records the first measured chain ≥99% and requests a graceful stop. Report transitions, learner wall time to snapshot, evaluation delay and second-GPU cost separately. This one-seed startup does not measure convergence.

Original and compact-input PPO controls on the 5060 use the same original training bank, 4,096 worlds, 64 steps and 200 updates. The compact condition feeds only the corresponding 85/85/87/89 coordinates to each actor. Both controls use the same 165-input PPO critic and update rules. Compare the native Open/Insert scores at equal sample counts. GPU contention with external evaluation changes wall time on this machine.

## Shared world-model screen

One shared model is fitted using balanced stage windows and 1,024 model updates. Half of 131,072 native transitions were collected using deterministic historical PPO actions. Half used the previous shared-WM actor and its exploration schedule. Fitting draws exclusively from training worlds. The independent world/fixture split is used for predictive validation. The Open/Insert reward reconstructs arm FK, velocity costs, opening predicates and native geometric reward terms from the predicted physical state. A force readout fitted on training data estimates the missing total upward force on the left hand.

Use `study_world_models.py collect --ppo-collector` and `fit --shared-only`, then `open_insert_reward.py --data ... --output ...` to calibrate the force readout. Use `fresh_world_model_directions.py run` in fresh processes with a common seed, 20 warmup steps, `--ppo-prefix` and `--dense-only`. Compare zero twice, signed random, signed learned scalar and signed `--open-calibration` directions. Run `summarize` on the resulting condition directories.

On the 94 eligible held-out Open/Insert starts, the analytical direction improved eight-step native dense return relative to zero. Its paired advantage over the random positive direction had a 95% interval crossing zero. The main learner continues using native PPO. The screen measures a short local update direction. The reports archive coverage, uncertainty and the native support change. [Measured results](qualification.json)
