# 开源控制库与资料检索

2026-11-16 补充：[强化学习真机部署与 AR5 仿真模型专项调研](RL_SIM2REAL_SURVEY.md)，包含 Part-Guided、ManiSkill2、LinkerBot、HandsOn 的源码入口与适用边界。

检索时间：2026-11-15。使用中文/英文搜索、官方文档、GitHub 仓库搜索 API，并核对仓库默认分支、README、关键接口和 Release。完整仓库 SHA 见 [sources.lock.json](../sources.lock.json)。以下均为项目自身的资料；未以博客或搜索摘要替代控制接口定义。

## 优先使用的官方资料

| 资源 | 已核对内容 | 本项目怎么用 |
| --- | --- | --- |
| [AR 产品页](https://www.rokae.com/cn/product/show/582/人形力控臂-太白AR.html) | AR5 是 5 kg 级七自由度力控臂，AR 系列存在不同腕型 | 确认产品系列；具体限制按本机完整型号核对 |
| [SDK·0.7.x-AR 总览](https://docs.rokae.com/docs/SDK--0-7-x-AR/) | AR 专版说明、方法、FAQ 和示例入口 | 主要语义依据 |
| [AR 机型专栏](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_ar_special/) | 左右臂、侧装、SDK / 控制器版本配套，示例用 `ArRobot` | 交付版本核对；不直接复制文档中有笔误的代码 |
| [C++ SDK](https://github.com/RokaeRobot/xCoreSDK-CPP/tree/061c2fb11f360f1585aae2776a4bb713b9e7c49c) | 头文件、示例、Apache-2.0 根许可；底层主要以预编译库分发 | 基础运控首选；公开接口不代表控制器闭源内环算法可重编译 |
| [C++ v0.7.1 Release](https://github.com/RokaeRobot/xCoreSDK-CPP/releases/tag/v0.7.1) | Linux x86_64/aarch64 和 Windows 包；源码仓库不带二进制 | 本次用 Linux x86_64 包完成链接验证 |
| [Python SDK](https://github.com/RokaeRobot/xCoreSDK-Python/tree/a135059bb14299983798fd7f18e9b3fcacf6813b) / [Release](https://github.com/RokaeRobot/xCoreSDK-Python/releases/tag/v0.7.1) | 示例和 `.pyi`；扩展模块另下载，区分平台和 Python ABI | 状态查询、工具和非实时业务；1 kHz 伺服本次采用 C++ |
| [官方 ROS 2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43) | Apache-2.0；README 为栈 0.0.4、Humble、SDK 0.7.1、控制器 ≥3.2.1；已有 AR5L/R URDF 与 MoveIt 配置 | 规划、可视化、position 轨迹控制的首选 ROS 入口 |
| [官方 ROS 2 在线手册](https://docs.rokae.com/docs/ROS2/rokae%20ros2使用手册/) | 手册已到 0.1.1，描述更多 AR 型号 | 手册超前于本次公开代码快照，launch 和机型支持必须回到源码核对 |
| [软件/文档下载页](https://docs.rokae.com/docs/DownLoad/) | 0.7.x、0.7.x-AR、0.8.x 文档分开；部分 PDF 仍标“筹备中” | 使用可读的在线文档；不虚构 AR 完整 PDF 下载包 |

### 最值得读的官方代码

以下路径均相对 [C++ SDK 固定版本](https://github.com/RokaeRobot/xCoreSDK-CPP/tree/061c2fb11f360f1585aae2776a4bb713b9e7c49c)：

| 路径 | 内容 / 注意事项 |
| --- | --- |
| `include/rokae/data_types.h` | `Torque` 不包含重力/摩擦；`MoveAbsJCommand::jointSpeed` 是关节速度比例 |
| `include/rokae/motion_control_rt.h` | RT 调度、状态同步、五种模式、阻抗刚度；其中 RT 辅助 `MoveJ()` 已标不建议使用 |
| `include/rokae/force_control.h` | NRT 力控、负载、带宽、摩擦系数的作用域 |
| `include/rokae/model.h` | 模型计算与 `getTorqueNoFriction()` |
| `example/move_example.cpp` | 非实时运动、命令 ID、执行事件查询；不能把 `unknown` 状态当作正常完成 |
| `example/rt/joint_position_control.cpp` | 位置回调流程；示例是其他机型，不能照抄六轴维度与预设姿态 |
| `example/rt/joint_impedance_control.cpp` | 七轴阻抗流程；示例增益与起始姿态不是 AR5 的标定参数 |
| `example/rt/torque_control.cpp` | 自定义力矩算法、零指令力矩；零指令不等于抱闸或已保证安全持位 |

公开 `xCoreSDK-CPP` 快照未定义 `ArRobot`，而官方 ROS 2 的七轴驱动使用 `xMateErProRobot`。本分支因此让 CMake 显式选择类名，默认不编译硬件入口，也不自动在不同类间回退。参见 [版本配套和编译步骤](BRINGUP.md)。

## 社区实现：借鉴用途与限制

| 项目 | 核对结果 | 判断 |
| --- | --- | --- |
| [KyonWan/rokae_python_wrapper](https://github.com/KyonWan/rokae_python_wrapper/tree/87ceb351f430c5dba17b06b8d4a1fadaee9865ea) | Apache-2.0；SDK 封装、单/双臂、ZMQ、插补和夹爪；原生库使用 LFS | 可参考服务与目标缓存设计；不能把网络客户端频率当成硬实时保证 |
| [KyonWan/lerobot_rokae](https://github.com/KyonWan/lerobot_rokae/tree/b1fdd2e0893fdf31b6d71d86b9ed5c4356d07e51) | Apache-2.0；Pico / SpaceMouse 遥操作、数据采集，依赖上一个子模块；policy runtime 自述仍属试验 | 后续采集数据有价值；不是已验证的本仓库 RL 真机部署器 |
| [chuankepang/rokae_control](https://github.com/chuankepang/rokae_control/tree/506292349daa00199827aa197a3c680e49533083) | 根许可 MIT；Python SDK 示例/包，树中带 0.6.0 原生库 | 作为 Python 用法参考；旧兼容说明和二进制不能代替厂商配套，根许可不自动覆盖第三方二进制 |
| [fiveages-sim/rokae-ros2-control](https://github.com/fiveages-sim/rokae-ros2-control/tree/bd52f4be18135f615e0b8a9c1f16d31b45ad0716) | README 面向 Ubuntu 24.04 / ROS 2 Jazzy，position command 与 q/dq/effort 状态；详细讨论状态流与生命周期 | 值得参考状态单一消费者与双臂退出；未发现统一根 LICENSE，不把它等同于官方驱动或直接复制实现 |
| [fiveages-sim/robot-descriptions-rokae](https://github.com/fiveages-sim/robot-descriptions-rokae/tree/159cf25913b49b59652c01453205a7ddca60de18) | AR5 SRS、CCS / CCS V2 模型；README 说明部分配置对关节 4 限位另有收紧；SRS 真机支持有限 | 可核对几何与腕型；不是出厂动力学/限位真值，需核对模型和资产许可 |
| [yzjjx/ROKAE_SR4_PD](https://github.com/yzjjx/ROKAE_SR4_PD/tree/e5e8845b52129b06995bfc645e3cc1d4e9ffdf54) | SR4 PD、动力学参数与力矩前馈研究；未发现根 LICENSE | 回答“珞石能否自定义 PD”的相关实例；机型不是 AR5，不能照抄参数或额外重力项 |
| [YanjunLIU-ac 动力学辨识](https://github.com/YanjunLIU-ac/Dynamic_Parameter_Identification_for_Rokae_xMate/tree/d5855f4731b00fc90061c838d66cc40c59f88c7d) | MATLAB 激励轨迹、最小参数、滤波、最小二乘与 Newton–Euler；未发现根 LICENSE | 方法学参考；旧 xMate 激励轨迹不直接在 AR5 执行 |
| [destroy314/rokae_imitation](https://github.com/destroy314/rokae_imitation/tree/ef03e99407293ed16368b143d635c3792e6cf4e5) | xMateER7Pro + 大寰夹爪，ZMQ、遥操作/策略部署；依赖旧 SDK 0.4.1.b；未发现根 LICENSE | 仅架构参考，不作为新 AR5 的基础依赖 |
| [3NTERS/Rokae_sim2real](https://github.com/3NTERS/Rokae_sim2real/tree/e5c39afcc15d3b07f2b436aea9199f44d100b11a) | ROS 2、标定、联调与使用说明；未发现根 LICENSE | 作为联调资料索引，未验证与本机型/策略兼容 |
| [cka-team/isaacsim_rokae_arm](https://github.com/cka-team/isaacsim_rokae_arm/tree/5cfd45fcebeb31bb6c9e10c6d2abbeac181fed53) | README 面向 `AR5_5_08L_W4C1C5` + Robotiq，Isaac Sim 差分 IK、轨迹插值；未确认根许可证 | 可参考七轴仿真路径规划；不是 AR5 真机力矩驱动，也不是本项目的 B06 双臂资产 |
| [SOLASOLAo/ServoJRTDemo](https://github.com/SOLASOLAo/ServoJRTDemo/tree/afeb023ddd15ed6647a38d8d45c7f86e806adef0) | 面向 SR5 的 SDK 0.7.1 ServoJ 框架、规划与发送线程分离；README 限定内部使用 | 仅作为调度设计与问题记录的资料线索，未复制代码；其 10 ms ServoJ 路线不能当成 AR5 1 ms 直接力矩环 |

“未发现根 LICENSE”是本次仓库树及 GitHub 元数据的结果，不对作者其他授权作法律判断。本分支只记录链接、来源及摘要，没有复制这些实现或模型。

## 可组合的通用库

| 库 | 用途 | 与 AR5 的边界 |
| --- | --- | --- |
| [Ruckig](https://github.com/pantor/ruckig/tree/91085469d2133089c285e2f34541255815390e2c)，MIT | 连续状态下带速度、加速度、jerk 约束的在线轨迹生成 | 用于未来 50 Hz 目标到 1 kHz 轨迹；不负责碰撞、力控或负载补偿 |
| [Pinocchio](https://github.com/stack-of-tasks/pinocchio/tree/a258911f8617d26ae0e9545d70acc6806d4a8e0d)，BSD-2-Clause | 刚体运动学、逆动力学、重力计算 | 需要已校准的 AR5 模型；URDF 可以加载不代表惯量正确，不包含完整驱动摩擦辨识 |

产品页写有 EtherCAT 通讯，不等于公开 SDK 开放了关节级裸 EtherCAT 帧、PDO 映射或任意伺服模式。本分支使用厂商支持的上位机以太网 SDK，不据宣传参数推导不存在的驱动接口。

## 检索范围和未解决事项

检索包含 `ROKAE AR5 xCore SDK torque gravity friction`、`珞石 AR5 开源 控制 SDK`、`AR5 ros2`、`rokae control`、`ROKAE_SR4_PD`、`Dynamic Parameter Identification Rokae` 等，以及官方组织和 GitHub 仓库 API。没有承诺“全网所有结果均已收录”。

补查 GitHub 仓库搜索 `AR5 rokae`、`rokae control`、`rokae torque` 和 `rokae SDK`。其中命中的 `Kane1440/lerobot_rokae` 在查询时仓库大小为零、提交接口返回 HTTP 409 `Git Repository is empty`，因此没有把搜索结果的“AR5 适配”描述当成可下载控制代码。新增结果及此排除原因记于锁定文件。

到货后仍需补全：完整型号/腕型/左右臂、固件与 SDK 配套、授权、AR5 专用力矩与变化率限制、RT 摩擦参数作用域、动力学模型和侧装标定。以上均不是从另一个机型的示例即可确定的参数。
