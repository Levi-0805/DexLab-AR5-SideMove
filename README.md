# DexLab-AR5

固定基座 AR5 双臂与 ZWHAND-B06 灵巧手的仿真训练，以及 AR5 基础运控资料和独立控制示例。

当前 `basicmove` 分支用于研究真实机械臂的控制接口、核对现有训练，并准备基础运动代码。训练审计基线为 `main@c86a2a5`；本分支保留该版本的训练实现，尚未修改训练控制器或部署策略到实机。

## AR5 如何控制

**现有“PD＋重力前馈”可以与 AR5 对齐，关键是明确补偿归属，并匹配真实控制器的响应。** AR5 的力控能力允许上层采用多种控制方式：

| 控制方式 | 上位机提供什么 | 适用场景 |
| --- | --- | --- |
| 非实时运动 | 目标关节角或末端位姿，由控制器规划轨迹 | 基础点到点运动，例如 `MoveAbsJ` |
| 实时关节位置 | 周期性七轴目标角 | 关节轨迹跟随、上层策略执行 |
| 实时笛卡尔位置 | TCP 目标位姿 | 末端轨迹与遥操作 |
| 实时关节／笛卡尔阻抗 | 平衡位置或位姿，以及刚度参数 | 柔顺跟随与接触任务 |
| 实时直接力矩 | 重力和摩擦补偿之外的指令力矩 | 自定义 PD 或阻抗算法 |

官方实时接口最高支持 1 kHz；具体接口、机型类和参数范围需与到货型号、控制器固件及 SDK 配套确认。详见 [控制模式](basicmove/docs/CONTROL_MODES.md) 和 [官方 SDK 说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/SDK_Intro/)。

### PD 与重力补偿的关系

当前训练使用绝对位置目标、PhysX 隐式 PD 和模型重力前馈。若未来选择真机直接力矩接口，并保留当前零目标速度的 PD，补偿归属可近似表示为：

```text
PD 力矩：       tau_pd = Kp * (q_target - q) - Kd * dq
仿真控制作用： tau_sim ≈ tau_pd + g_sim(q)
SDK 发送：      Torque::tau = tau_pd
真机控制器：   tau_actuator ≈ tau_pd + g_controller(q) + f_controller(q, dq, ...)
```

**SDK 的 `Torque` 不包含重力和摩擦补偿；不能把仿真的 `PD＋g` 总力矩原样发送，否则会重复补偿重力。** 上式用于说明补偿归属，实际还存在内环、滤波、限幅和传动。位置或阻抗接口则发送其对应目标，不发送上式中的自定义 PD 力矩。[官方力矩说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_torque_control/)

## 资料与代码入口

| 内容 | 入口 |
| --- | --- |
| 基础运控总览与示例说明 | [basicmove/README.md](basicmove/README.md) |
| 官方 SDK、ROS 2、社区控制代码、模型与辨识资料 | [资料索引](basicmove/docs/RESOURCES.md) |
| 各控制模式、力矩语义、重力和摩擦补偿 | [控制模式](basicmove/docs/CONTROL_MODES.md) |
| 当前训练的控制路径、参数与源码证据 | [训练审计](basicmove/docs/TRAINING_AUDIT.md) |
| 部署路线选择、测量项目和训练对照实验 | [训练改进方案](basicmove/docs/TRAINING_PLAN.md) |
| SDK 获取、编译和现场基础运动步骤 | [联调说明](basicmove/docs/BRINGUP.md) |
| 固定来源版本与软件验证结果 | [来源锁定](basicmove/sources.lock.json) · [验证记录](basicmove/docs/VALIDATION.md) |

独立 C++ 示例位于 [ar5_basicmove.cpp](basicmove/cpp/ar5_basicmove.cpp)，提供 `state`、`movej`、`stream` 和 `impedance`。运动子命令默认查询控制器并打印计划，实际运动需显式添加执行参数；完全离线的入口见下方。

## 离线快速运行

以下示例不需要 Isaac Sim、PyTorch、厂商 SDK 或机械臂。在仓库根目录执行：

```bash
cmake -S basicmove -B basicmove/build-offline -DCMAKE_BUILD_TYPE=Release
cmake --build basicmove/build-offline -j2
ctest --test-dir basicmove/build-offline --output-on-failure
basicmove/build-offline/trajectory_preview --delta-rad 0.01 --duration-s 4
python3 basicmove/scripts/preview_pd_torque.py basicmove/examples/pd_torque.json
```

`trajectory_preview` 输出五次轨迹的相对角位移与运动边界。`preview_pd_torque.py` 用假设数据比较仿真 `PD＋g`、SDK 的 PD 残差和重复补偿后的差额；它只做算术，不生成经过硬件验证的电机命令。

## 后续如何改进训练

1. **选定执行接口。** 先验证真实位置和关节阻抗的跟随与接触响应；需要独立控制 Kp/Kd 时，再验证直接力矩下的上位机 PD。
2. **校准真实闭环。** 核对左右臂关节顺序、零位、侧装方向、TCP、手和转接板负载，测量增益、滤波、时延与实际限制。
3. **同步仿真执行链。** 保留 50 Hz 策略层，评估独立的 1 kHz 执行层；将相同的插值、限速、延迟和补偿净误差纳入仿真。
4. **逐项做对照实验。** 依次验证执行器、执行链、测量驱动随机化和任务学习改进，再决定修改 `main`。完整步骤见 [训练改进方案](basicmove/docs/TRAINING_PLAN.md)。

## 现有仿真任务

| 任务 | 内容 | 脚本入口 |
| --- | --- | --- |
| [SmallBoxHolding](tasks/SmallBoxHolding/README.md) | 双臂抬起小箱并连续保持 3 秒 | `scripts/train.py` |
| [SideMove / Stage1 Probe](tasks/SideMove/Stage1Probe/README.md) | 左推、右手从底部接住，重心稳定越过桌沿 | `scripts/side_move/stage1_probe.py` |
| [SideMove / Stage2 Probe](tasks/SideMove/Stage2Probe/README.md) | 右手下降形成间隙，左手从底部插入；归档 U200 策略 | `scripts/side_move/stage2_probe.py` |
| [SideMove / Stage3 Probe](tasks/SideMove/Stage3Probe/README.md) | 掌部或拇指侧向支撑抬升；归档 V1 U500 策略 | `scripts/side_move/stage3_probe_v1_side.py` |
| [SideMove / Stage4 Probe](tasks/SideMove/Stage4Probe/README.md) | 归档 U400 策略；两组独立随机化测试完成 3 秒保持 | `scripts/side_move/stage4_probe.py` |
| [SideMove / Joint Training](tasks/SideMove/JointTraining/README.md) | 四个独立 LHTB 风格 PPO 学习器、在线复位状态库及物理规则切换 | `scripts/side_move/joint.py` |
| [SideMove Reference](tasks/SideMove/Reference/README.md) | 演示完整三阶段路线的物理规则控制器 | `scripts/side_pivot_reference.py` |

[SideMove 总览](tasks/SideMove/README.md)记录各阶段关系。各 Probe 为独立实验；Stage1 的公开 50 Hz R7 配方使用固定奖励和随机初始化 PPO，本地 fast 实验另行记录。训练与评估命令以各任务 README 为准，运行时状态库、权重和日志不提交 Git。

## 仿真训练环境

使用已配置的 **Isaac Sim 5.1 / Isaac Lab 0.47.2 / Python 3.11 / PyTorch 2.7** 环境。机器人 USD 基础资产通过 Git LFS 保存。

```bash
git clone --branch basicmove git@github.com:jiamandu/DexLab-AR5.git
cd DexLab-AR5
git lfs pull
python -m pip install -e .
python -m pytest -q
```

训练命令需使用对应 Isaac Lab 环境的 Python。独立基础运控示例无需安装训练包。

## 机器人与训练约定

- 策略输出 **26 维相对模型零位的绝对关节角目标**：左臂 7、左手 6、右臂 7、右手 6。另有 20 个关节保留资产中的 PhysX mimic 联动约束。
- 目标映射为 `clamp(action * scale, joint_limits)`；ready 姿态可初始化输出偏置，但不改变这一绝对目标定义。
- 物理频率 300 Hz，策略频率 50 Hz。动作 scale、探索预算和奖励按任务配置。
- 关节限位、联动关系和资产来源见 `assets/AR5/joint_config.json` 与 `assets/AR5/provenance.json`。
- 仿真使用模型重力补偿，保留原资产碰撞配置；B06 力矩限制为仿真占位参数，尚未完成硬件标定。

## 验证范围

基础运控示例已完成离线构建、官方 SDK 0.7.1 Linux x86_64 编译与链接。SDK 构建下 **7 项 CTest 通过**，PD 算例 **6 项行为测试通过**。详细条件见 [验证记录](basicmove/docs/VALIDATION.md)。

本次未连接或驱动机械臂。软件构建结果尚未验证到货固件兼容性、实际周期、负载补偿精度或已有策略的实机表现；各仿真任务的成功率需结合其独立验证范围理解。

## 许可证

训练代码采用 MIT 许可证。SmallBoxHolding 来源于 [DexLab-OpenArm](https://github.com/jiamandu/DexLab-OpenArm)。B06 资产许可见 `assets/AR5/B06-LICENSE`，机器人资产来源随资产记录；资料索引中的第三方项目按各自许可使用。
