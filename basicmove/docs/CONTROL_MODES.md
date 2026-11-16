# 控制模式、PD、重力与摩擦

2026-11-16 补充：[控制器参数获取与逆向/辨识边界](CONTROLLER_PARAMETERS.md)，包含 HMI 动力学前馈开关、加密 `.rpa` 备份，以及官方模型库的实际静态符号检查。

核对基准：官方 SDK·0.7.x-AR 文档、公开 C++ SDK `061c2fb`、官方 ROS 2 `d6a508c`。接口存在与本机型/固件授权可用是两件事；到货机器以完整型号和控制器报告为准。

## 各层接口接收什么

| 模式 | 主要接口 / 指令 | 用户给定 | 与现有训练的关系 |
| --- | --- | --- | --- |
| 非实时关节运动 | `MoveAbsJCommand` → `moveAppend` → `moveStart` | 目标七轴角度、速度、转弯区 | 适合基础点到点运动；控制器规划时间轨迹 |
| RT 关节位置 | `RtControllerMode::jointPosition`，返回 `JointPosition` | 每 1 ms 七轴位置 | 与训练的“输出目标角”相近，内部伺服模型不等于 PhysX PD |
| RT 笛卡尔位置 | `cartesianPosition`，返回 `CartesianPosition` | TCP 相对基座的 4×4 位姿 | 需匹配 TCP、基座、冗余轴和 IK；当前策略不是该输出空间 |
| RT 关节阻抗 | `jointImpedance` + `setJointImpedance` | 七轴平衡位置与刚度 | 支持柔顺跟随；不能假设与仿真 Kp、Kd 一一对应 |
| RT 笛卡尔阻抗 | `cartesianImpedance` | TCP 平衡位姿、笛卡尔刚度等 | 属于另一种任务空间控制器 |
| RT 直接力矩 | `torque`，返回 `Torque` | 七轴补偿之外的指令力矩 | 可实现自定义 PD / 阻抗算法；需确认补偿、限幅和变化率 |

来源：[官方 SDK 接口](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_API/)、[RT 头文件](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/motion_control_rt.h)、[指令类型](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/data_types.h)。表格描述的是接口语义，不是对所有 AR5 交付配置的实机认证。

现有公开 RT 阻抗入口主要设置刚度，不能据此承诺可独立配置任意 Kd。没查到完整的 `(q_ref, dq_ref, Kp, Kd, tau_ff)` 电机级 MIT 五参数直通接口，**不等于不能实现 PD**：可以在上位机实时力矩回调内计算 PD。

## “发 PD 力矩”与“执行纯 PD 总力矩”

令 `q_ref` 为目标角，`dq_ref` 为目标角速度，用户可以计算：

```text
tau_user = Kp * (q_ref - q) + Kd * (dq_ref - dq)
```

根据官方力矩 FAQ 和 `Torque` 注释，控制器实际力矩的概念关系是：

```text
tau_total ≈ tau_user + g_hat(q, base, payload) + f_hat(q, dq, ...)
```

这只是补偿项归属示意，实际还经过滤波、内环、限幅和硬件传动。**在此语义下再把完整 `g_hat` 加入 `Torque::tau` 会重复补偿。** 若仿真期望的总力矩为 `PD + g_sim`，初步对齐思路是 SDK 发送 PD 残差，由真机控制器补偿自身重力；还要辨识模型差异，不能直接声称迁移等价。

来源：[官方力矩 FAQ](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_torque_control/)、[`Torque` 定义](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/data_types.h#L454)。FAQ 中给出的 xMate 力矩限制表**不是 AR5 限制表**，不能搬用。

未确认到通用的“关闭 RT 底层重力补偿”接口。若未来确实需要无补偿总力矩试验，应先取得厂商针对该固件的明确说明。把估计重力取负发下去属于另一个可能抵消支撑力的控制律，不应作为基础联调办法。

## 前馈与反馈要区分

重力补偿通常依据位置、质量、质心和安装方向计算，是**模型前馈**。摩擦补偿也通常依据辨识模型或观测器提供前馈/估计补偿。扭矩传感器读数用于闭环才是力矩反馈。物体与手之间的接触摩擦，和电机/减速器内部摩擦又是不同对象。

高负载时优先把基础参数做对：

- 控制器本体动力学参数、扭矩传感器零偏和温漂。
- 末端手、转接板、工具的质量、质心、惯量；更换工具后重新核对。
- 安装姿态，尤其左右臂侧装时各自的基座方向；不能把左右臂参数直接复制。
- 持物后的载荷分配、速度和加速度引起的惯性 / 科氏项。

双臂共同支撑一个物体时，不能把整个物体质量同时作为两侧的固定负载，期望它自动解决支撑分配。已在机器人模型中的灵巧手质量，也不能再作为新增负载重复计入。实际支持力来自接触与控制；需要通过负载定义、测量和模型逐一核实。

## 摩擦接口的已确认范围

公开 `ForceControl_T::setFriction(std::array<double, DoF>, ec)` 注释给出无量纲系数 `[0,1]`、默认各轴 `0.9`，并写明 `fcStart()` 后生效、`fcStop()` 后失效。这是 **NRT 力控模块的已公开作用域**。RT 力矩 FAQ 提到可调整摩擦补偿解决漂移，但没有足够依据保证此函数对每款 AR5 RT 固件同样有效；需向厂商确认 RT 对应参数、持久化和作用域。

来源：[官方 force_control.h](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/force_control.h#L301)、[v0.7.0 变更](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/CHANGELOG.md)。本分支示例不修改此系数。

不能从“SDK 总力矩不包含摩擦”推导“应自行再叠加摩擦”。典型库仑 + 黏性模型 `fc*tanh(dq/v0)+fv*dq` 只能作为辨识候选；静摩擦、迟滞和温度效应需要测量，未验证时不应凭估计数值直接写入真机。

## 力矩读数不能混用

| 数据 | 含义 | 使用要点 |
| --- | --- | --- |
| `tau_m` | 连杆端关节扭矩传感器反馈，Nm | 不是完整的电机输出；不能凭它直接辨识全部传动摩擦 |
| `tau_c` | SDK 指令关节力矩，Nm | 不是补偿后的总力矩；仅在相应 RT 状态下有意义 |
| `motor_tau` | 电机实际反馈转矩，Nm | 与关节侧比较前要核对减速比、符号和测量位置 |
| `getEndTorque()` 的 external | 控制器根据测量和模型估算的外部力矩 | 是估计值，受负载、模型、标定和运动影响 |

来源：[官方力矩相关状态](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_torque_control/)、[getEndTorque 接口说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/csharp/csharp_method/)。采样时还要保存时间、位置、速度、指令、模型与传感器配置，避免拿不同步的数据相减。

## 模型库和实时调度

公开模型库有 `getTorqueNoFriction()`，可分出惯性、科氏和重力项；旧 `getTorque()` / `getTorqueWithFriction()` 已被移除。函数存在并不证明所购 AR5 的所有动力学参数都已随公开模型库交付，AR 机型、侧装方向与负载支持需核实。[model.h](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/model.h)

`setControlLoop(..., useStateDataInLoop=true)` 配合 1 ms 订阅，让 SDK 在回调前更新状态。不要再启一个线程同时 `updateRobotState()` 消费同一数据流。回调里只做有界计算和读取缓存，日志、文件、网络业务、Python 策略推理放到外层；低频策略和 1 kHz 伺服通过带时间戳的目标缓冲衔接。[官方 RT 调度定义](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/include/rokae/motion_control_rt.h#L79)
