# SideMove Joint Training PPO Ultra

PPO Ultra reproduces the November 18 RTX 4070 Ti SUPER SideHold-v2 training recipe. From the repository root, use the project's Isaac Lab Python environment with Isaac Sim 5.1, Isaac Lab 2.3 (isaaclab package 0.47.2) and PyTorch 2.7. A Git LFS checkout supplies the robot USD.

```bash
git lfs pull
python scripts/side_move/joint.py train --task ppo-ultra --headless --output outputs/sidemove/ppo-ultra
```

Run the following command in the same revision on the evaluation GPU. Both hosts must see the same writable training directory, for example through a shared mount. On a two-GPU host select the second device using `CUDA_VISIBLE_DEVICES=1` on the evaluator alone.

```bash
python scripts/side_move/evaluate_ppo_queue.py --run outputs/sidemove/ppo-ultra
```

The learner exports a frozen policy after update 1 and every 100 updates. The evaluator scores 512 held-out starts per skill with mean actions, 256 uninterrupted chains from original Push starts, and 512 starts per skill with training noise. Results appear in `external-evaluations/`. The first deterministic chain score of at least 99% requests a stop at the next learner boundary. With only the learner running, snapshots accumulate until evaluation and the training budget is 5,000 updates. Resume an interrupted learner with `--checkpoint outputs/sidemove/ppo-ultra/latest.pt`. A resumed run restores learner and bank statistics and begins new simulated episodes.

The preset uses 4,096 worlds, 64 controls per rollout, seed 20261116, the original 165 observations, four independent PPO actor–critic pairs and random network initialization. Each update collects 262,144 native transitions. The sampler reuses contact measurements and the next-state exploration scale. Physics runs at 300 Hz and the controller at 50 Hz. Compare sample counts and learner elapsed time to the same frozen success threshold. Record evaluator GPU time separately.

Forty percent of Stage 1 training resets sample one of three physical phases. Historical PPO U3800 supplied one state of left contact, edge approach and receiver support for each of 2,041 successful training trajectories out of 2,048. Both the reset bank and its checksum receipt ship in `assets/reset_banks/SideMovePushUltra-v1.{pt,json}`. Evaluation always uses the original held-out starts. Curriculum episodes are recorded separately from original-start success and full chains. The initial policies never load the teacher. Reusing these states amortizes their original collection and teacher-training costs.

[Default configuration](../../../../configs/SideMoveJointPPOUltra.json) · [Push bank provenance](../../../../assets/reset_banks/SideMovePushUltra-v1.json) · [SideHold-v2 task contract](../SideHold-v2/README.md)
