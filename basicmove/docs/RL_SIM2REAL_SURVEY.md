# 珞石强化学习、真机部署与仿真模型调研

检索与源码核对日期：2026-11-16。检索中文/英文网页、论文原文、作者项目页及 GitHub 仓库；沿论文链接检查训练、仿真控制器和真机执行代码。以下“真机实验”指作者报告的实验，本次没有连接机械臂、运行第三方训练或复现其成功率。固定版本与关键文件见 [rl_sim2real_sources.json](../reports/rl_sim2real_sources.json)。

## 结论

- **有珞石机械臂做 RL 仿真训练并部署真机的公开案例。** 最直接的是 Part-Guided 3D RL 与 ManiSkill2，均使用 **xMate3 Pro，不是 AR5**。前者公开了 SAC 训练、动力学仿真和真机执行脚本，是当前最值得先读的项目。
- **有 AR5 的公开仿真模型，包含 MuJoCo MJCF、URDF 和 Isaac 仿真工程。** LinkerBot 资产仓库包含 AR5-07 / AR5-08 左右臂；HandsOn 使用 AR5-08 + Wuji 手，并报告定性真机迁移。但公开模型参数不等于出厂动力学标定。
- **本次未确认到 AR5 专用、完整可复现的“RL 训练 + 真机部署 + 已辨识执行器模型”开源交付。** AR5 的 IL / VLA / WAM 仿真与真机案例不能自动归为 RL。也未找到出厂位置、速度、电流伺服及摩擦补偿的完整开源实现。

## 1. 首选参考：Part-Guided 3D RL

[论文与 PDF](https://arxiv.org/abs/2404.17302) · [作者代码](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/tree/43635c6910e214675b2841d2e091f7943713bfe9)

该项目用七轴 xMate3 Pro + Robotiq 夹爪，完成开门、开抽屉和转水龙头。训练使用 Stable-Baselines3 SAC；仿真基于 SAPIEN，代码有质量、惯量、碰撞模型及关节 drive，属于动力学仿真。

关键源码（相对上述固定版本）：

| 文件 | 能学到什么 |
| --- | --- |
| [SAC 训练](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/algorithms/rl_iam/sac/sac_train_segpts_PNfeat.py) | 视觉/点云观测与 RL 学习入口；实际路径比 README 多一层 `sac/` |
| [URDF](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/assets/descriptions/fixed_xmate3_robotiq.urdf) | 七轴机械臂、夹爪、相机的几何与动力学描述；meshes 在同一仓库 |
| [仿真控制配置](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/assets/configs/fixed_xmate3_robotiq_sensors_low_res.yml) | `pd_joint_delta_pos`；七轴动作范围 ±0.05 rad，当前配置刚度 3000、阻尼 100、关节摩擦 0 |
| [仿真 PD](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/agents/controllers/general_pd_joint_pos.py) | 目标取当前关节角加增量；每个物理步写 drive target，配置 stiffness/damping |
| [补偿项](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/agents/controllers/combined_controller.py) | `compute_passive_force(external=False)` 后写入 `set_qf()`；仿真包含模型被动力补偿，不是无补偿的裸 PD |
| [真机执行](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/test/real_exps/SB3_opencabinet.py) | SAC 推理→动作反归一化→当前关节角加增量→发送目标与刚度、阻尼 |
| [ROS 控制适配](https://github.com/THU-VCLab/Part-Guided-3D-RL-for-Sim2Real-Articulated-Object-Manipulation/blob/43635c6910e214675b2841d2e091f7943713bfe9/arti_mani/test/real_exps/xmate3Robotiq.py) | 发布 `JointControlCommand`，订阅 `ImpedanceRobotState`；另有线程版 `_new.py` |

它与 locomotion 常见架构非常接近：

```text
SAC：观测 → Δq（7）+ 夹爪（1）
             ↓
       q_target = q_measured + Δq
             ↓
ROS JointControlCommand(q_target, stiffness, damping, ...)
             ↓
外部 xmate3-pro / JointImpedanceController → 机械臂
```

**需要注意的缺口：**

1. `ArtiMani` 默认物理频率 500 Hz、策略频率 20 Hz。真机代码有等状态、重复发送及夹爪等待；类中出现 `Rate(10)` 不足以证明整个真机循环固定 10 Hz，不能据此称它为 50 Hz 或 1 kHz 策略部署器。
2. 真机脚本当前使用 `Kp=[200,200,200,200,50,50,50]`、`Kd=[20,20,20,20,10,10,10]`，与当前仿真 YAML 数值不同。这些是作者实验参数，不能作为 AR5 出厂参数。
3. README 明确要求另外安装 xmate3-pro ROS 包和 `JointImpedanceController`；本仓库的 Python 适配器没有给出那个高频硬件控制器的完整实现。**公开训练和执行链路，不代表所有硬件依赖已随仓库交付。**
4. 仿真关节 drive、上位机阻抗算法、控制柜内环，是三个不同层级。这里没有找到厂商电流环、传动摩擦补偿或位置伺服源码。

迁移到 AR5 时，应借鉴动作语义与控制分层；替换机器人模型、负载和相机标定、状态接口及真机后端。七轴维度相同不代表轴序、限位或动力学相同，也不能直接把旧 ROS 消息映射为 AR5 SDK 的任意 Kp/Kd 接口。

## 2. 第二个确定的 RL 真机案例：ManiSkill2

[论文 PDF](https://arxiv.org/pdf/2302.04659) · [ManiSkill2 固定版本 v0.5.3](https://github.com/haosulab/ManiSkill/tree/v0.5.3)

论文 §5.3 明确使用 ROKAE xMate3Pro + Robotiq + RealSense D415，对 PickCube 的点云 RL 策略做真机评估，50 次实验报告成功率 60%。这是明确的珞石 RL sim-to-real 证据，不应将同节另一个运动规划实验一并算作 RL。

可直接阅读：

- [xMate3 控制配置](https://github.com/haosulab/ManiSkill/blob/493be36121a9dd06071a57172274babe617b789f/mani_skill2/agents/configs/xmate3/defaults.py)：关节位置、关节增量、末端位置增量、末端位姿增量；其下仍通过关节 PD drive 执行。当前文件机械臂刚度 1000、阻尼 100、力矩上限 100，是该仿真配置。
- [PD 控制器](https://github.com/haosulab/ManiSkill/blob/493be36121a9dd06071a57172274babe617b789f/mani_skill2/agents/controllers/pd_joint_pos.py)。
- [模型下载定义](https://github.com/haosulab/ManiSkill/blob/493be36121a9dd06071a57172274babe617b789f/mani_skill2/utils/download_asset.py)：`xmate3_robotiq` 是额外资产，下载 URL 与 SHA256 在代码中，不是源码树缺少 URDF 就代表模型不公开。该下载包本次未实际下载验证。

此版本仓库没有与 Part-Guided 同等清楚的珞石真机执行目录；不能仅凭论文和通用训练教程承诺一键复现原真机实验。旧 ManiSkill2 仓库已迁移，复现时固定 v0.5.3；不要将现行 ManiSkill 的任意默认机器人配置当作论文配置。

## 3. AR5 模型：优先看 LinkerBot 与 HandsOn

| 项目 | 已核对的公开内容 | 对 AR5 的实际价值与边界 |
| --- | --- | --- |
| [linker-sim-assets](https://github.com/linker-bot/linker-sim-assets/tree/d0224b8da58802fe7cb2e35dcc9771693c4543b6) | AR5-07 / AR5-08 左右臂 URDF、MJCF、mesh；组件、单元、工作站组合与生成器 | 已有 MuJoCo 格式，可减少重新导入模型的工作。mesh 通过 Git LFS；本次未找到根 LICENSE，使用与再分发前须核对具体资产授权 |
| [linker-sim-isaac](https://github.com/linker-bot/linker-sim-isaac/tree/119f600a4120639f340355bb1a8499e1236d5388) | AR5-08 配置、PhysX / Newton 控制配置、显式/隐式位置 PD、速度与 effort 控制实现 | 可研究 Isaac 场景和控制器组织；MIT 根许可不自动说明所有第三方资产许可，也不意味着已开源厂商固件 |
| [HandsOn](https://github.com/TsinghuaC3I/HandsOn/tree/c9598b53fc2a01355e74837de397bd7b2b1ab602) · [论文 PDF](https://arxiv.org/pdf/2610.26765) | AR5-08 + Wuji Hand，Isaac/PhysX 任务、机器人描述、数据与策略评估入口；论文附录 F 报告定性真机轨迹 | 与 AR5 硬件直接相关；主要是示范数据、IL/VLA/WAM，不能标为 PPO/SAC 部署案例。定性迁移不等于已完成成套量化真机评估 |
| [ROKAE 官方 ROS 2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43) | AR5 URDF、Gazebo、MoveIt、SDK 驱动 | 官方基础参照；已查 AR5 Gazebo position 配置不能视为已辨识执行器动力学 |

**最接近当前 DexLab 资产的模型入口：**

- [AR5-08 左臂 MJCF](https://github.com/linker-bot/linker-sim-assets/blob/d0224b8da58802fe7cb2e35dcc9771693c4543b6/src/linker_robot_assets/assets/components/arms/ar5_08/variants/left/arm.mjcf)；[右臂目录](https://github.com/linker-bot/linker-sim-assets/tree/d0224b8da58802fe7cb2e35dcc9771693c4543b6/src/linker_robot_assets/assets/components/arms/ar5_08/variants/right)。文件名是 `AR5_5_08L/R_W4C4A6`，与当前训练资产的型号家族接近，末端手和安装件仍需替换核对。
- 独立臂 MJCF 当前是 position actuator，`kp=1000, kv=4`。某些组合工作站则转换为 torque motor；**不能假定所有 XML 的 ctrl 都是目标角度。**
- [AR5+O6 物理参数说明](https://github.com/linker-bot/linker-sim-assets/blob/d0224b8da58802fe7cb2e35dcc9771693c4543b6/docs/ar5-o6-physics.zh-CN.md)明确区分仿真选型参数、运行时控制器和真机额定参数；组合模型的重力补偿、限矩和增益不应复制为 AR5 真值。
- [HandsOn 机器人资产说明](https://github.com/TsinghuaC3I/HandsOn/blob/c9598b53fc2a01355e74837de397bd7b2b1ab602/docs/robot-assets.md)明确记录：即便 mesh 与公开参照相同，benchmark 的质量、质心、惯量、effort 和腕部限位仍有差异。它不是出厂标定模型。

因此，“有开源动态仿真模型”这个问题可以回答 **有**；“已经准确复现 AR5 出厂伺服动力学”还不能这样回答。本次只读源码和论文，没有加载上述完整 LFS 资产做物理仿真验证。

## 4. 底层控制与动力学：能找到什么

| 项目 | 实际提供 | 缺什么 |
| --- | --- | --- |
| [ROKAE_SR4_PD](https://github.com/yzjjx/ROKAE_SR4_PD/tree/e5e8845b52129b06995bfc645e3cc1d4e9ffdf54) | `src/PD_con.cpp`：显式 PD 和限矩；`src/PD_CON_SR4.cpp`：读 q/dq、1 ms 状态流与 RT torque 回调；`src/rnea.cpp`：Pinocchio RNEA；MuJoCo XML/URDF | SR4 六轴示例，没有 AR5 标定；`RNEA_PD.cpp` 是空文件，不能宣称已交付融合 RNEA 的完整控制器。未发现根 LICENSE；本次未实机复现 |
| [xMate 动力学辨识](https://github.com/YanjunLIU-ac/Dynamic_Parameter_Identification_for_Rokae_xMate/tree/d5855f4731b00fc90061c838d66cc40c59f88c7d) | MATLAB 激励轨迹、回归/最小参数、滤波和最小二乘等 | 能借鉴辨识流程，不能搬用为 AR5 动力学或摩擦参数；未发现根 LICENSE |
| [官方 xCoreSDK C++](https://github.com/RokaeRobot/xCoreSDK-CPP/tree/061c2fb11f360f1585aae2776a4bb713b9e7c49c) | API、示例、模型计算接口；实时位置、阻抗与力矩接口 | 核心库以编译产物交付；本次未找到出厂伺服和完整摩擦补偿源码 |
| [rokae_python_wrapper](https://github.com/KyonWan/rokae_python_wrapper/tree/87ceb351f430c5dba17b06b8d4a1fadaee9865ea) / [lerobot_rokae](https://github.com/KyonWan/lerobot_rokae/tree/b1fdd2e0893fdf31b6d71d86b9ed5c4356d07e51) | SDK 上位机封装、通信、遥操作与数据采集 | 可参考系统集成，不能等同于驱动内环开源或已完成 RL sim-to-real 验证 |

对您原先的 50 Hz 位置目标架构，现有案例说明**不必等出厂位置伺服源码才能开始仿真研究**。但低速抓取案例的成功，不能保证高负载、快速接触任务也能忽略执行器差异。

有两条可选路线，尚未在本机上验证：

1. **关节位置/阻抗接口：** 用真机数据拟合目标到 q/dq 的动态响应，包括延迟、滤波、饱和、死区及负载依赖；仿真匹配该闭环响应并做参数随机化。无需完整还原每一个厂商内环。
2. **RT torque + 自定义 PD：** 上层继续输出位置目标，在受支持的实时后端实现自己的反馈律，减少位置伺服的不确定性。必须先核对 AR5 专版 SDK 和本机固件；[官方力矩语义](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_torque_control/)说明输入不含控制器叠加的重力、摩擦补偿，仿真中要对齐这部分，不能重复加同一补偿。

两条路线都需要实际辨识负载惯量、摩擦残差、关节限矩和时延；模型能加载、策略能输出动作，都不构成这一步的替代。

## 5. 其他线索与排除结果

| 线索 | 核对结论 |
| --- | --- |
| [MPC-Guided RL 采摘论文](https://www.mdpi.com/2673-2688/7/4/124) | 报告 MuJoCo + ROKAE xMate SR5、BC 预训练后 PPO 微调与温室实验；文末数据按请求提供，本次未找到配套公开训练、模型和部署仓库。可读论文，不列为已交付开源项目 |
| [DexScale](https://edem-ai.github.io/dexscale.github.io/) / [EmbodiChain](https://github.com/DexForce/EmbodiChain) | 有数据生成、仿真及策略迁移线索，但主要是仿真数据驱动的模仿策略；未完成其珞石模型、真机驱动的逐文件核对，不列为已确认 RL 全链路 |
| [GenH2R](https://genh2r.github.io/) / [代码](https://github.com/chenjy2003/genh2r) | 作者补充材料明确使用 xMate3 ER，仿真训练用 Franka、动作是 6D 笛卡尔；主方法是 IL，不应因比较了 RL baseline 就将整个项目称为 RL |
| [3NTERS/Rokae_sim2real](https://github.com/3NTERS/Rokae_sim2real/tree/e5c39afcc15d3b07f2b436aea9199f44d100b11a) | 已查 README 和驱动主要是标定、通信、ROS 轨迹下发；名称不足以证明有 RL 训练链路 |
| [wangjun268/mujoco_arm_ppo](https://github.com/wangjun268/mujoco_arm_ppo/tree/51785e6b17e0a4f5c8f093b5d94ada08092290ea) | 有 xMate Pro7 的 MuJoCo/PPO、mesh 和 ROS 展示；已查模型中存在零重力配置，ROS README 明确其链路不是向真机下发。不能作为已完成真机 sim-to-real 的证据 |
| [wenjw666/hil-serl-for-rokae](https://github.com/wenjw666/hil-serl-for-rokae/tree/433852ab0c237c21af90f3af3c0d29630f9756bd) | 是 HIL-SERL 的公开 fork；已查 README 和服务端仍依赖 Franka / libfranka / serl_franka_controllers，未确认珞石适配和真机结果。不要仅根据仓库名称选择它 |
| [Gen2Dex](https://arxiv.org/abs/2610.24392) | 确实有 residual RL 和轨迹真机回放，但原文是真实 xArm + Wuji，不是 ROKAE；从珞石案例中排除 |

检索还覆盖 AR5 / AR5-08 / xMate / ROKAE / 珞石与 reinforcement learning、PPO、SAC、SERL、RLinf、Isaac、MuJoCo、sim2real、joint impedance 等组合。GitHub 未登录 API 中途限流后，继续用作者仓库、Git 浅克隆目录树和固定版本原始文件核对。否定结论限定为这次公开检索，不能排除私有、未索引或其他分支上的实现。

## 建议阅读顺序

先读 Part-Guided 的真机执行脚本、仿真 PD 和补偿代码，建立完整控制链路；再读 ManiSkill2 §5.3 和 xMate3 配置；随后核对 LinkerBot AR5-08 MJCF 与本机完整型号，最后用 HandsOn 看 AR5 上更完整的场景与策略评估组织。主训练框架是否改控制方式，应在 AR5 实机接口与闭环响应测试之后决定。
