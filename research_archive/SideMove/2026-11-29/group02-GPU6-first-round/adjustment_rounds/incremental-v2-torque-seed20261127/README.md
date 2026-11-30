# incremental-v2-torque-seed20261127

这是原有组内尝试，不是新训练。原 v1/v2 等后缀保留，不改写用户定义的四组编号。

原协议类型：torque；原 parent_iteration：1700。

## 参数与思路

[参数比较](parameter_comparison.json)相对冻结 Ultra 第2800轮配置，**不代表相邻尝试的单因素差异**；实际 runner 覆盖与原协议另行核对。

| 参数 | 冻结参考 | 本次声明 |
|---|---|---|
| recipe | `sidemove-joint-sidehold-v2` | `sidemove-lab-torque-v1` |
| minibatch | `8192` | `2048` |
| epochs | `5` | `3` |
| save_every | `50` | `10` |
| actor_lr | `5e-05` | `1e-05` |
| bank_path | `assets/reset_banks/SideMoveJointSideHold-LabNative.pt` | `assets/reset_banks/SideMoveLabTorque-v1.pt` |
| lhtb_reference | `not recorded` | `{'repository': 'https://github.com/jiamandu/LHTB', 'commit': 'e698aed02980aa5e02ab99617c601c8c020332ea', 'independent_actor_critic_optimizers': True}` |
| min_free_gpu_gb | `2.0` | `0.75` |
| initialization | `Four independent Actors and Critics with fresh random weights and native physically qualified reset states` | `Four random actor/critic pairs; freshly qualified new-model physical resets; no teacher weights` |
| actor_lr_by_stage | `[5e-05, 5e-05, 5e-05, 1e-05]` | `[1e-05, 1e-05, 1e-05, 1e-05]` |
| min_actor_lr_by_stage | `[5e-06, 5e-06, 5e-06, 5e-07]` | `[2e-06, 2e-06, 2e-06, 2e-06]` |
| push_start_fraction | `0.4` | `0.0` |
| push_starts_path | `assets/reset_banks/SideMovePushUltra-LabNative.pt` | `None` |
| robot_profile | `not recorded` | `dexgym-lab` |
| migration_notes | `not recorded` | `PPO Ultra optimization and four skills retained. Start with new-model qualified resets; legacy Push intermediate-state curriculum is disabled until recollected on this model. Single RTX 4060 uses inline evaluation; runtime is not the 4070 Ti SUPER baseline.` |

## 原始代码、结果与失败

每个结果保留原分母和作用范围；没有结果文件不视为成功。视频未保存时不补造，现有视频见本组 videos/index.json。

- [cartesian_increment.py](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/cartesian_increment.py>)
- [initial-chain.json](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/initial-chain.json>)
- [result.json](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/initial-diagnostics/result.json>)
- [launch.json](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/launch.json>)
- [metrics.jsonl.gz](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/metrics.jsonl.gz>)
- [predicate_monitor.py](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/predicate_monitor.py>)
- [protocol.json](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/protocol.json>)
- [recovery_interventions.py](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/recovery_interventions.py>)
- [train_incremental_recovery.py](<../../../evidence/local_recovery/reports/incremental-v2-torque-seed20261127/train_incremental_recovery.py>)
