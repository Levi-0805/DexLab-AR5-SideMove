> [统一交接文档](docs/handoff/AR5B06_UNIFIED_HANDOFF_20261205.md)：实验技术参数、全部视频、接续状态及阻塞说明。

> [仿真视频与详细介绍](docs/simulation-videos/2026-12-05/README.md)：输入输出、策略、控制频率、轮次、结果和限制。

> Latest training snapshot (2026-12-05): [experiments/sidemove-local4060-20261205/README.md](experiments/sidemove-local4060-20261205/README.md)

# DexLab-AR5

2026-12-01 手部阶段成果：[四指托底与自然拇指侧向支撑](reports/SideMoveWholeHandMerge/2026-12-01/RESULTS.zh-CN.md)，包含第 1050 轮权重、仿真视频、物理轨迹、评估数据及上午/下午参数对比。

For the current Levi migration, read [SideMove PPO Ultra with native PhysX PD](docs/SideMoveUltraNativePD.md).

Simulation tasks for the fixed-base AR5 dual arm robot and ZWHAND-B06 dexterous hands. Policies command 26 **absolute joint positions relative to model zero**: left arm 7, left hand 6, right arm 7, right hand 6. Twenty additional joints retain the asset's PhysX mimic constraints.

## Tasks

| Task | Purpose | Entry point |
| --- | --- | --- |
| [SmallBoxHolding](tasks/SmallBoxHolding/README.md) | Bilateral lift and 3-second hold of a small box | `scripts/train.py` |
| [SideMove](tasks/SideMove/README.md) / [Stage1 Probe](tasks/SideMove/Stage1Probe/README.md) | Left push, right underside reception, stable center of mass beyond the table edge | `scripts/side_move/stage1_probe.py` |
| [SideMove](tasks/SideMove/README.md) / [Stage2 Probe](tasks/SideMove/Stage2Probe/README.md) | Right lowering, natural gap and left underside insertion; archived U200 policy | `scripts/side_move/stage2_probe.py` |
| [SideMove / Stage3 Probe](tasks/SideMove/Stage3Probe/README.md) | Archived V1 U500 lift with palm-or-thumb side support | `scripts/side_move/stage3_probe_v1_side.py` |
| [SideMove / Stage4 Probe](tasks/SideMove/Stage4Probe/README.md) | Archived U400 policy; complete 3-second holding on two independent fresh-DR tests | `scripts/side_move/stage4_probe.py` |
| [SideMove / Joint Training](tasks/SideMove/JointTraining/README.md) | Four independent LHTB-style PPO learners, online reset banks and physical rule handoffs; training on 4070 | `scripts/side_move/joint.py` |
| [SideMove / Joint Training PPO Ultra](tasks/SideMove/JointTraining/PPOUltra/README.md) | Physical Push curriculum and asynchronous native evaluation | `scripts/side_move/joint.py train --task ppo-ultra` |
| [SideMove Reference](tasks/SideMove/Reference/README.md) | Physical rule controller demonstrating the full three-stage route | `scripts/side_pivot_reference.py` |

Each probe is an independent experiment. Stage1 uses one fixed reward recipe and ordinary PPO from random network weights. The local experimental fast variant is separate from this published 50 Hz R7 recipe.

## Installation

Use a configured **Isaac Sim 5.1 / Isaac Lab 0.47.2 / Python 3.11 / PyTorch 2.7** environment. The robot USD base asset is stored with Git LFS.

```bash
git clone git@github.com:jiamandu/DexLab-AR5.git
cd DexLab-AR5
git lfs pull
python -m pip install -e .
python -m pytest -q
```

Run commands using the Python interpreter from that Isaac Lab environment. Task READMEs contain complete bank, validation, training and evaluation commands. Runtime banks, checkpoints and logs are generated locally and excluded from Git.

## Robot and physics

Joint limits, linkage ratios and provenance are in `assets/AR5/joint_config.json` and `assets/AR5/provenance.json`. Physics runs at 300 Hz; these tasks use 50 Hz control. Action scales, exploration budgets and reward definitions are task specific. Motor targets use `clamp(action * scale, joint_limits)` without target integration. Initial ready postures can initialize the output bias without changing this zero-offset mapping.

The simulation retains the supplied asset's collision configuration and uses gravity compensation. B06 effort limits are simulation placeholders rather than calibrated hardware specifications. See each task's validation scope before interpreting a success rate.

## License

Training code is MIT. SmallBoxHolding derives from [DexLab-OpenArm](https://github.com/jiamandu/DexLab-OpenArm). B06 asset licensing is included in `assets/AR5/B06-LICENSE`; robot asset provenance is recorded alongside the assets.

### SideMove Native 第四版

固定桌面上的箱子 XY/Yaw 课程、实际接近、四阶段 PPO 及独立评估见 [SideMoveRobustV4](docs/SideMoveRobustV4.md)。当前起点验收通过不等于策略已完成广范围搬运。
