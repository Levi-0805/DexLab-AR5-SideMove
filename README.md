# DexLab-AR5

AR5 双臂与 ZWHAND-B06 灵巧手的 **SmallBoxHolding** 仿真训练，以及独立的 **SidePivotReference** 规则参考。
SmallBoxHolding 移植自 `DexLab-OpenArm` 的 `openarmBoxLiftIdentifiedV4Hold3sCurriculum`；规则参考不改变其训练代码、模型和服务。

## 侧推开口搬箱参考

新增 [SidePivotReference](docs/SidePivotReference.md)：1 kg 箱体、平台宽度与箱体长边同为 64 cm，执行左推→重心过边→重力倾转开缝→左手插底→双手调平抬起保持。双臂底座固定，没有新增平移自由度。

原生 PhysX 记录验证了 4.27 cm 自然开缝、最终每手四指底部承力、整箱离台至少 10.4 cm 并保持超过 3 s。**掌面侧壁承力仍为 0 N，因此完整掌贴壁抓姿尚未合格。** 这是确定性规则样例，没有训练策略，也不是鲁棒性成功率。视频、逐帧数据、碰撞检查和复现命令见文档；生成入口为 `scripts/side_pivot_reference.py`。

## 安装与运行

在已配置 **Isaac Sim 5.1 / Isaac Lab 0.47.2 / Python 3.11 / Torch 2.7** 的环境中运行。
机器人 USD 大文件通过 Git LFS 保存。

```bash
git clone git@github.com:jiamandu/DexLab-AR5.git
cd DexLab-AR5
git lfs pull
python -m pytest -q
python scripts/train.py --headless --num-envs 16 --smoke --log-dir logs/smoke
python scripts/train.py --headless --task SmallBoxHolding --num-envs 1024 --updates 3000
```

本机运行环境是 `/home/jiamandu/miniconda3/envs/env_isaaclab/bin/python`。
已提交源码可用 `python scripts/launch.py --python /path/to/isaaclab/python` 冻结复制后启动独立 systemd 用户服务。
运行目录为 `~/dexlab-ar5-experiments/`，当前指针为 `logs/SmallBoxHolding-current.json`。
运行 `python scripts/status.py` 查看训练进度。停止时使用当前指针里的确切 unit：`systemctl --user stop <unit>`；不会自动重启。
TensorBoard 日志位于当前运行的 `training/tensorboard`。

## 控制与 AR5 参数

左右各 7 个臂关节、6 个手驱动，共 **26 动作**；另外 20 个手指关节使用资产的 PhysX mimic 约束。
动作顺序固定为左臂 7、左手 6、右臂 7、右手 6，详细名称来自 `assets/AR5/joint_config.json`。

```text
q_target = clamp(0 + action_scale * raw_action, joint_limits)
```

臂和手都是相对模型零位的绝对角目标。原始高斯动作不裁到 `[-1,1]`，因此可以表示大于一个 scale 的绝对角。
没有上一动作累加、ready 姿态偏置、低通积分或速度积分；ready 仅用于复位和新随机策略输出头的偏置初始化。
PPO 保存实际采样的原始高斯动作计算概率；关节限位只作用于执行目标。

- 物理 **300 Hz**、决策 **50 Hz**。固定同一动作时，目标保持不变。
- 从 AR5 原始模型提取的臂关节原点长度包括 **332 mm / 278.2 mm** 主臂段。
  `scripts/calibrate.py` 在新 ready 姿态计算掌部平移 Jacobian，并加入 80 mm 手指接触点的转动杠杆。
  每关节 scale 约为 `0.20 m / effective_lever`，限制在 0.25–1.8 rad/动作单位。
- 初始臂噪声按每关节约 **10 mm** 局部接触点探索设定，约 **0.015–0.068 rad**；多关节独立采样会叠加位移，10 mm 不是整手总位移上限。
  手部 scale 为 `[.40,.30,.45,.45,.45,.45]`，初始角噪声为 `[.045,.035,.05,.05,.05,.05]` rad。
- 标准差可学习，下界为初始值的 0.15 倍，上界在 800 更新内从 2.5 倍降到 1.2 倍。
  熵系数从 **0.001** 在前 **300 更新**线性降到 0，不沿用上游固定 0 的设置。
- 臂 PD 采用资产中的 600/38 与 120/8；B06 为 1.5/.045。保留 108/66/19 Nm 臂限幅和 1 Nm 手仿真占位限幅。
  主动关节速度上限设为臂 1.5、手 2.5 rad/s；被动联动关节可有更高瞬时速度。
  使用模型重力补偿，联动关节重力按传动比回传主动关节。

这些是仿真设计参数，不将 B06 占位力矩或近似联动解释为已标定硬件参数。
详细数值、几何来源与哈希见 `configs/SmallBoxHolding.json` 和 `assets/AR5/provenance.json`。

## 任务与学习

保留上游 200 g、210×255×185 mm 箱体与 10 s 回合。AR5 固定肩高 1.05 m，任务台面高 0.38 m；箱心从 `[.40,0,.4725]` 抬到 `[.40,0,.5725]` m。
初始两掌基座在 Y=±0.25 m，避免箱体 ±5 cm XY、±15° yaw 和倾斜随机化引起初始穿模。

保留 precision-hold-v4 的接近、接触、抬升、目标位置、姿态、稳定性、碰桌与终端成功奖励，以及保持进度的势函数差分。
使用完整八角点高度计算离桌净空。箱体必须双手接触、净空 >7 cm、目标误差 <3 cm、姿态误差 <10°、线速度 <.08 m/s、角速度 <.3 rad/s、机器人碰桌力 <1 N，连续达到课程要求才成功。

训练保持时长为 **0.5→1→2→3 s**，两次课程评估 ≥85% 升级；20%/35%/50% 预算截止也会升级，并单独标记原因。
定期选优始终使用 **完整 DR、第一回合、3 s / 150 个连续 50 Hz 样本**，报告分母和 Wilson 95% 下界。
最终权重另用三个独立种子测试。课程短保持成功率不作为正式 3 秒成功率。

保留箱体质量 .16–.24 kg、摩擦 .65–.95、初始位置/倾斜、编码器误差、位姿偏置/噪声/丢帧随机化。
原 30 Hz 下 0–66.7 ms 位姿延迟在 50 Hz 下取最近的 0/20/40/60 ms。

演员仍使用 **150 维公开输入**，不含真接触力、真速度或隐藏保持进度；critic 使用 **172 维**，额外获得真状态。
两个独立 MLP 各输出一侧 13 动作，使用共同团队奖励和一个特权团队 critic，联合概率执行 clipped PPO。
这是明确的算法简化：没有复制上游两套 critic、escnn/SymDex 依赖或无关的训练编排。

采用 3×256 ELU 网络，固定物理单位归一化放在模型内部；新随机权重和空 Adam 状态启动，不加载上游策略。
actor 学习率 3e-5→5e-6、critic 3e-4→5e-5；5 epochs、clip .2、梯度裁剪 .5、联合 KL>.04 提前停止。
相比上游 30 Hz，gamma=`.99**.6`、GAE lambda=`.95**.6`、rollout=120 步/2.4 s；dense reward 同步换算，终端 +5000 和势差系数 300 不变。
PopArt 在每个 rollout 边界更新价值尺度并保持原始价值预测，输出层 Adam 状态同步清除。

## 验证与来源

`tests/` 覆盖绝对控制、联动重力、连续保持物理门槛、势函数、有限回合 GAE、课程和价值尺度变换。
`--smoke` 检查原生有限状态、重复命令、部分复位隔离、联动误差；随后故意构造穿透接触以验证两类力传感器，这段仅作传感器验证，绝不作为抓取成功或训练数据。
当前纯随机策略的零成功率不代表训练完成；启动验证只证明训练流程可运行。

上游：<https://github.com/jiamandu/DexLab-OpenArm>，参考提交 `fd8f46ca3c6550b812fcbcf4090401516f88910c`。
`reward_shaping.py`、`contract.py`、`observations.py` 从该 MIT 项目抽取，保留 MIT 许可证。
AR5/B06 资产来自用户指定的 `AR5新版_双T槽立柱_方形连接件_可动B06_完整仿真_20261108.zip`；手的 Apache-2.0 许可证见 `assets/AR5/B06-LICENSE`。
运行时只携带 USD、关节配置与来源，不打包原压缩包里的 CAD、旧渲染、历史报告和生成中间文件。
USD 仅清除导入器对两个空法兰 visual 的无效引用，不修改模型装配尺寸或碰撞几何；资产内部自碰撞保持原始关闭设置，外部接触启用。
