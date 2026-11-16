# AR5 基础运控与开源资料

检索日期：2026-11-15。基于 `main@c86a2a5c9b04dc67a7425404d1f350702ba34a35` 新建 `basicmove`；此目录独立于 `ar5/` 训练包。

## 先回答控制模式问题

1. **AR5 可以通过实时力矩接口实现上层 PD，但这与“裸 PD 总力矩”不是同一个接口语义。** 官方 `Torque` 定义排除重力、摩擦；控制器会叠加补偿。已查公开接口中没有确认到关闭底层重力补偿的通用开关，也未找到与关节电机 MIT 模式完全等价的五参数直通接口。见 [控制模式与力矩语义](docs/CONTROL_MODES.md)。[官方力矩说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_torque_control/)
2. **当前远端 main 已有重力前馈。** SmallBoxHolding、SideMove Stage1，以及通过 Stage1 复用场景的 Joint Training，都调用 PhysX 重力补偿力并写入 effort target。不能以“完全无重力补偿 PD”为前提修改它。这里只做源代码审计，未运行训练或改变控制器。[训练审计及代码证据](docs/TRAINING_AUDIT.md)
3. **重力补偿、摩擦补偿和接触力反馈要分开。** 前两者通常是模型前馈；关节扭矩传感器构成反馈。末端负载、质心和侧装重力方向错误，不能靠盲目增加 PD 增益解决。`setFriction()` 在公开头文件中被限定为 `fcStart()` 后生效，不能直接断言它会修改所有 RT 力矩模式。[官方接口定义](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/force_control.h#L301)

## 阅读入口

| 内容 | 入口 |
| --- | --- |
| 各模式补偿、参数获取、加密备份与模型库静态分析线索（2026-11-16） | [CONTROLLER_PARAMETERS.md](docs/CONTROLLER_PARAMETERS.md) |
| 珞石 RL 真机案例、AR5 MuJoCo/Isaac 模型、底层控制源码及未解决缺口（2026-11-16） | [RL_SIM2REAL_SURVEY.md](docs/RL_SIM2REAL_SURVEY.md) |
| 官方 SDK、ROS 2、社区控制库、模型及辨识资料的选择依据 | [RESOURCES.md](docs/RESOURCES.md) |
| 位置 / 阻抗 / 力矩模式，重力与摩擦补偿由谁处理 | [CONTROL_MODES.md](docs/CONTROL_MODES.md) |
| 现有训练实际做了什么、后续迁移需要对齐什么 | [TRAINING_AUDIT.md](docs/TRAINING_AUDIT.md) |
| 三种部署路线、具体训练改进与对照实验顺序 | [TRAINING_PLAN.md](docs/TRAINING_PLAN.md) |
| SDK 版本、型号、负载检查与实机命令步骤 | [BRINGUP.md](docs/BRINGUP.md) |
| 检索时的仓库 SHA、日期与许可分类 | [sources.lock.json](sources.lock.json) |
| 本地验证范围和结果 | [VALIDATION.md](docs/VALIDATION.md) |

建议先走 **官方 C++ SDK → 非实时 MoveAbsJ → 实时关节位置 → 关节阻抗 → 另行验证直接力矩**。官方 ROS 2 已有 AR5L/AR5R 配置，适合随后接入 MoveIt，但该版本 AR5 的 ros2_control 配置主要导出 position command，不能因此当成 effort 控制驱动。[官方 ROS 2 源码](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43)

## 无机械臂也能运行

从仓库根目录执行，不需要 Isaac Sim、PyTorch 或厂商 SDK：

```bash
cmake -S basicmove -B basicmove/build-offline -DCMAKE_BUILD_TYPE=Release
cmake --build basicmove/build-offline -j2
ctest --test-dir basicmove/build-offline --output-on-failure
basicmove/build-offline/trajectory_preview --delta-rad 0.01 --duration-s 4
basicmove/build-offline/trajectory_preview --delta-rad 0.01 --duration-s 4 --csv /tmp/ar5-step.csv
```

预览的是 **相对角位移**，CSV 不是真机绝对目标。采用五次多项式，起终点速度、加速度为零；固定起终点的示例不能直接用作每 20 ms 重置一次的在线策略插补器。在线目标需要连续继承速度、加速度，可参考 Ruckig。

另有仅依赖标准 Python 的 PD / 重力补偿算例，不使用 SDK：

```bash
python3 basicmove/scripts/preview_pd_torque.py basicmove/examples/pd_torque.json
python3 basicmove/tests/test_pd_torque.py
```

输出仿真 `PD+g`、SDK 应发送的 PD 残差，以及重复加入重力后的差额。算例值为假设数据，输出没有限幅、滤波或硬件有效性保证，不能直接作为电机命令。完整训练建议见 [TRAINING_PLAN.md](docs/TRAINING_PLAN.md)。

## 独立 C++ 示例

| 子命令 | 功能 | 默认行为 |
| --- | --- | --- |
| `state` | 查询版本、七轴位置/速度/测量力矩、基座、末端负载和软限位 | 不发送运动或上下电指令 |
| `movej` | 非实时 `MoveAbsJCommand`，由控制器规划 | 连接后只打印计划 |
| `stream` | SDK 1 ms 调度的七轴关节位置指令 | 连接后只打印计划 |
| `impedance` | 同一轨迹，改用 RT jointImpedance，显式传入七轴刚度 | 连接后只打印计划 |

代码见 [ar5_basicmove.cpp](cpp/ar5_basicmove.cpp)。运动需额外传入 `--execute --expect-model`。每次仅改变一个关节，幅度不超过 0.02 rad；其余六轴从当次实测位置构造目标。所有目标需在控制器软限位内留出 0.01 rad。上述值是示例的演示边界，**不是厂商规格，也不检查碰撞或载荷能力**。

SDK 的连接、对象初始化和断开可能影响已有命令队列或控制连接，因此 `state` 和计划模式也仅供空闲机械臂、无其他控制客户端时使用。真正完全离线的入口是 `trajectory_preview`。

编译 SDK 示例、选择 `xMateErProRobot` / `ArRobot` 和实机操作步骤都在 [BRINGUP.md](docs/BRINGUP.md)。本次只完成软件离线验证，**没有连接或驱动机械臂**。

## 分支范围

本分支只新增 `basicmove/` 并增加根 README 入口；不修改训练任务、奖励、观测、模型或已有 checkpoint。没有把第三方 SDK 二进制、整份手册或其他项目源码复制进仓库。检索是公开资料的可核验快照，不代表穷尽所有私有交付包；交付固件及标定参数仍需在实机上确认。
