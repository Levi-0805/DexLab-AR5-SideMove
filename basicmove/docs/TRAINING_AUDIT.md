# 当前 main 的控制审计

源版本：[`c86a2a5c9b04dc67a7425404d1f350702ba34a35`](https://github.com/jiamandu/DexLab-AR5/tree/c86a2a5c9b04dc67a7425404d1f350702ba34a35)。这是源代码审计，不代表某个未记录的本地 checkpoint 一定来自此版本，也没有代替 Isaac Lab 实际运行验证。

## 当前不是完全无重力前馈的 PD

| 路径 | 代码证据 | 判断 |
| --- | --- | --- |
| SmallBoxHolding | [`_apply_action` 获取重力补偿并写 effort target](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/small_box_holding.py#L121) | 位置目标 + PhysX 重力前馈 |
| SideMove Stage1 | [`physics` 每个物理子步写入重力补偿](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/side_move/stage1_probe/env.py#L203) | 同样有重力前馈 |
| SideMove Joint Training | [`JointEnv` 构造 Stage1Env](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/side_move/joint/env.py#L18)；[`advance` 调用 base.physics](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/side_move/joint/env.py#L172) | 复用同一控制路径；应以实际代码调用为准 |
| SidePivot Reference | [`compensate()`](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/reference/scene.py#L63) | 参考控制场景也有重力补偿 |

[`ar5/control.py`](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/control.py#L8) 的 `gravity_feedforward()` 还按 mimic 传动比将从动关节负载映射给独立驱动关节，然后只给 active IDs 写入输出。

执行器使用 `ImplicitActuatorCfg`，目标角来自 `absolute_targets(action, scale, limits)`。因此更准确的描述是：

```text
q_target = clamp(action * scale, limits)
控制作用 ≈ PhysX 隐式位置/速度驱动 + PhysX 模型重力前馈
```

这里的公式用于描述控制结构，不是对 PhysX 求解器、饱和顺序或实际电机力矩的精确展开。它也不是从力矩传感器得到的重力“反馈”。

## 已查参数与输出约定

- 输出 26 维绝对关节位置，相对模型零位：左臂 7、左手 6、右臂 7、右手 6。臂切片是 `[0:7]` 和 `[13:20]`；手的六个驱动目标不能发给七轴机械臂 SDK。
- 物理步长 `1/300 s`，策略/控制步长 `0.02 s`。这和真机 SDK 的 `1 ms` 是不同层次。
- [`joint_config.json`](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/assets/AR5/joint_config.json) 中两臂的基础 `Kp=[600,600,600,600,120,120,120]`、`Kd=[38,38,38,38,8,8,8]`；部分任务还对增益进行随机化。
- 同文件的臂 effort 值是 `[108,108,66,66,19,19,19] Nm`。这些是仓库仿真配置，**没有据此确认实机 SDK 允许的指令/总力矩上限**。
- 已检索 `ar5/` 中 friction / coulomb / viscous 等相关实现，发现物体/桌面等接触摩擦设置，未确认有独立的电机库仑/黏性摩擦补偿或完整的真实驱动摩擦辨识模型。

证据：[Stage1 场景执行器](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/side_move/stage1_probe/scene.py#L24)、[步长与增益随机化](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/tasks/side_move/stage1_probe/env.py)、[动作映射](https://github.com/jiamandu/DexLab-AR5/blob/c86a2a5c9b04dc67a7425404d1f350702ba34a35/ar5/control.py#L4)。

## 以后再改训练时要解决的实际差异

| 项目 | 当前仿真 | 真机需确认 |
| --- | --- | --- |
| 补偿归属 | PhysX 给出模型重力 | 控制器重力 + 摩擦补偿，SDK 力矩是残差 |
| 内环 | PhysX 隐式驱动 | 位置伺服、阻抗或自定义 RT 力矩环，先选定一种 |
| 增益 | 仿真 Kp/Kd 与部分随机化 | 真实刚度、阻尼、带宽与滤波，不能直接照抄 |
| 时间 | 300 Hz 物理，50 Hz 策略 | 1 kHz SDK + 低频策略，延迟、抖动、失联处理 |
| 模型 | 当前 USD、固定基座与仿真手 | 实物腕型、左右臂、零位、安装方向、TCP 与负载 |
| 限制 | 仿真 effort/速度限制 | 该 AR5 的连续/峰值/指令力矩、变化率、温度和负载限制 |
| 摩擦 | 接触材料摩擦为主 | 驱动摩擦辨识与控制器已有补偿的残差 |

推荐先完成低幅值轨迹及静态持位记录，明确最终采用位置、阻抗还是 PD 残差力矩，再在另一个实验分支拟合闭环响应、补偿误差和时延。当前已有重力前馈，后续工作重点不是简单增加一个重力项，而是对齐模型和执行语义。

具体路线、速度目标约定、隐式/显式 PD 区别、采样指标和逐项对照实验见 [TRAINING_PLAN.md](TRAINING_PLAN.md)。

没有修改 `ar5/`、`configs/`、`assets/`、`tasks/` 或现有训练脚本。本分支也不加载、转换或部署当前策略。

可用标准 Python 重做 AST 调用与文件摘要检查，不会导入训练包：

```bash
python3 basicmove/scripts/audit_training.py
```

本次输出保存在 [training_audit.json](../reports/training_audit.json)。它验证的是补偿相关调用存在及复用链条，不声称已测量实际执行力矩。
