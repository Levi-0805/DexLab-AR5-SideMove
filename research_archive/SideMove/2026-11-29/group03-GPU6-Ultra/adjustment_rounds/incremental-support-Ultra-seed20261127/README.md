# incremental-support-Ultra-seed20261127

这是原有组内尝试，不是新训练。原 v1/v2 等后缀保留，不改写用户定义的四组编号。

原协议类型：Ultra；原 parent_iteration：2800。

## 参数与思路

[参数比较](parameter_comparison.json)相对冻结 Ultra 第2800轮配置，**不代表相邻尝试的单因素差异**；实际 runner 覆盖与原协议另行核对。

| 参数 | 冻结参考 | 本次声明 |
|---|---|---|
| minibatch | `8192` | `2048` |
| epochs | `5` | `3` |
| actor_lr | `5e-05` | `1e-05` |
| actor_lr_by_stage | `[5e-05, 5e-05, 5e-05, 1e-05]` | `[1e-05, 1e-05, 1e-05, 1e-05]` |
| min_actor_lr_by_stage | `[5e-06, 5e-06, 5e-06, 5e-07]` | `[2e-06, 2e-06, 2e-06, 2e-06]` |

## 原始代码、结果与失败

每个结果保留原分母和作用范围；没有结果文件不视为成功。视频未保存时不补造，现有视频见本组 videos/index.json。

- [cartesian_increment.py](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/cartesian_increment.py>)
- [chain-25.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/chain-25.json>)
- [chain-50.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/chain-50.json>)
- [result.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/chain-diagnostics-25/result.json>)
- [result.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/chain-diagnostics-50/result.json>)
- [initial-chain.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/initial-chain.json>)
- [result.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/initial-diagnostics/result.json>)
- [launch.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/launch.json>)
- [launcher.log.gz](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/launcher.log.gz>)
- [metrics.jsonl.gz](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/metrics.jsonl.gz>)
- [predicate_monitor.py](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/predicate_monitor.py>)
- [protocol.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/protocol.json>)
- [recovery_interventions.py](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/recovery_interventions.py>)
- [skills-25.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/skills-25.json>)
- [skills-50.json](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/skills-50.json>)
- [train_incremental_recovery.py](<../../../evidence/local_recovery/reports/incremental-support-Ultra-seed20261127/train_incremental_recovery.py>)
