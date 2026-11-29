# identity-bc-mc-ppo-native-v2

这是原有组内尝试，不是新训练。原 v1/v2 等后缀保留，不改写用户定义的四组编号。

原协议类型：Four-private-policy PPO after supervised branch-compatible initialization；原 parent_iteration：2800。

## 参数与思路

[参数比较](parameter_comparison.json)相对冻结 Ultra 第2800轮配置，**不代表相邻尝试的单因素差异**；实际 runner 覆盖与原协议另行核对。

| 参数 | 冻结参考 | 本次声明 |
|---|---|---|
| num_envs | `4096` | `2048` |
| minibatch | `8192` | `2048` |
| epochs | `5` | `3` |
| actor_lr | `5e-05` | `3e-06` |
| target_kl | `0.025` | `0.02` |
| actor_lr_by_stage | `[5e-05, 5e-05, 5e-05, 1e-05]` | `[3e-06, 3e-06, 3e-06, 3e-06]` |
| min_actor_lr_by_stage | `[5e-06, 5e-06, 5e-06, 5e-07]` | `[1e-08, 1e-08, 1e-08, 1e-08]` |

## 原始代码、结果与失败

每个结果保留原分母和作用范围；没有结果文件不视为成功。视频未保存时不补造，现有视频见本组 videos/index.json。

- [align_lift_side_reward.py](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/align_lift_side_reward.py>)
- [chain-10.json](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/chain-10.json>)
- [result.json](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/chain-diagnostics-10/result.json>)
- [launch.json](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/launch.json>)
- [metrics.jsonl.gz](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/metrics.jsonl.gz>)
- [motor_identity_init.py](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/motor_identity_init.py>)
- [predicate_monitor.py](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/predicate_monitor.py>)
- [protocol.json](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/protocol.json>)
- [train_identity_bc_ppo.py](<../../../evidence/local_recovery/reports/identity-bc-mc-ppo-native-v2/train_identity_bc_ppo.py>)
