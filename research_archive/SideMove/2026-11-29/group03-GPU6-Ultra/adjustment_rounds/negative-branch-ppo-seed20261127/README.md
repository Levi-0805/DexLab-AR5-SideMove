# negative-branch-ppo-seed20261127

这是原有组内尝试，不是新训练。原 v1/v2 等后缀保留，不改写用户定义的四组编号。

原协议类型：未保存统一描述；见原始结果；原 parent_iteration：2800。

## 参数与思路

[参数比较](parameter_comparison.json)相对冻结 Ultra 第2800轮配置，**不代表相邻尝试的单因素差异**；实际 runner 覆盖与原协议另行核对。

| 参数 | 冻结参考 | 本次声明 |
|---|---|---|
| minibatch | `8192` | `2048` |
| epochs | `5` | `3` |
| actor_lr | `5e-05` | `1e-05` |
| bank_path | `assets/reset_banks/SideMoveJointSideHold-LabNative.pt` | `/home/aaa/workspace/sidemove-lift-recovery-20261127/artifacts/SideMoveNegativeBranch-development-v1.pt` |
| actor_lr_by_stage | `[5e-05, 5e-05, 5e-05, 1e-05]` | `[1e-05, 1e-05, 1e-05, 1e-05]` |
| min_actor_lr_by_stage | `[5e-06, 5e-06, 5e-06, 5e-07]` | `[2e-06, 2e-06, 2e-06, 2e-06]` |
| requires_physics_validated_inputs | `True` | `False` |
| recovery_bank | `not recorded` | `development-v1; not production-qualified` |

## 原始代码、结果与失败

每个结果保留原分母和作用范围；没有结果文件不视为成功。视频未保存时不补造，现有视频见本组 videos/index.json。

- [chain-25.json](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/chain-25.json>)
- [development-skills-25.json](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/development-skills-25.json>)
- [launch.json](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/launch.json>)
- [metrics.jsonl.gz](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/metrics.jsonl.gz>)
- [protocol.json](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/protocol.json>)
- [recovery_interventions.py](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/recovery_interventions.py>)
- [train_negative_recovery.py](<../../../evidence/local_recovery/reports/negative-branch-ppo-seed20261127/train_negative_recovery.py>)
