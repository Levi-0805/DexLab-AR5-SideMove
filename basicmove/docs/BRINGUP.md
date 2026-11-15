# 从编译到基础运动

本分支没有连接机械臂。下面是供现场操作者执行的步骤；SDK 编译成功不能替代实机联调。

## 先记录实际交付版本

用 HMI 或交付清单记录完整型号、左右臂、腕型、控制器版本、SDK 版本和架构。可填写 [commissioning.template.json](../commissioning.template.json)；它只是记录表，不会被程序读取，也不会配置控制器。

官方 AR 专栏列出两条配套线：

| 控制器系列 | SDK 系列 |
| --- | --- |
| `3.0.1.6.ARxxxx` | `0.5.1.ar_x` |
| `3.2.1.C224.2026xxxx` | `0.7.1.ar_x` |

来源：[AR 专栏](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_ar_special/)。公开 SDK 0.7.1 README 要求控制器 ≥3.2.1。不能只看文档页的“0.7.x”就覆盖旧交付软件；没有在本次工作中升级任何固件。

公开 C++ SDK / 官方 ROS 2 的七轴路径使用 `xMateErProRobot`；AR 专版文档示例使用 `ArRobot`。选定的头文件、库和固件必须配套。本例要求明确传 `BASICMOVE_ROBOT_CLASS`，不会替你自动回退。若厂商交付包使用 `ArRobot`，用该包重新编译；公开 SDK 不含此类型时编译失败是预期的版本不匹配提示。

## 编译

仅离线轨迹测试参见 [主入口](../README.md)。以下硬件示例的链接验证平台为 Linux x86_64、GCC 11.4、CMake 3.22，其他架构需重新编译验证。

从仓库根目录取公开参考 SDK 和对应库：

```bash
mkdir -p basicmove/vendor
git clone https://github.com/RokaeRobot/xCoreSDK-CPP.git basicmove/vendor/xCoreSDK-CPP
git -C basicmove/vendor/xCoreSDK-CPP checkout 061c2fb11f360f1585aae2776a4bb713b9e7c49c
curl -fL https://github.com/RokaeRobot/xCoreSDK-CPP/releases/download/v0.7.1/xCoreSDK-0.7.1-linux-x86_64.tar.gz \
  -o basicmove/vendor/xCoreSDK-0.7.1-linux-x86_64.tar.gz
sha256sum basicmove/vendor/xCoreSDK-0.7.1-linux-x86_64.tar.gz
tar -xzf basicmove/vendor/xCoreSDK-0.7.1-linux-x86_64.tar.gz -C basicmove/vendor/xCoreSDK-CPP
```

本次下载包 SHA256：`ccc125c41f0f72712eb12835f80a5be5fa62429ca045bc5476fe1be224b36270`。下载库只用于本地构建，`vendor/` 已忽略，不提交到仓库。aarch64 包名不同；不能混用 x86_64 库。Python 包还需匹配 CPython ABI。[官方库下载说明](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/lib/README.md)

确认此 SDK 与实机配套后：

```bash
cmake -S basicmove -B basicmove/build-sdk -DCMAKE_BUILD_TYPE=Release \
  -DBASICMOVE_WITH_SDK=ON \
  -DXCORE_SDK_ROOT="$PWD/basicmove/vendor/xCoreSDK-CPP" \
  -DBASICMOVE_ROBOT_CLASS=xMateErProRobot
cmake --build basicmove/build-sdk -j2
ctest --test-dir basicmove/build-sdk --output-on-failure
basicmove/build-sdk/ar5_basicmove --help
```

SDK 自带 `external/Eigen` 时会自动找到；否则指定 `-DXCORE_EIGEN_INCLUDE=/path/containing/Eigen`。本例静态链接 `libxCoreSDK.a` 和存在时的 `libxMateModel.a`，不自动下载依赖或改变系统配置。

## 现场准备

机械臂应牢固安装，路径和工作区可见，操作员能触及急停。初次只测试单臂，不拿物体，不运行策略；已安装的灵巧手/工具仍要计入正确的负载。按厂家步骤核对软限位、零位和扭矩传感器标定。标定或负载识别自身可能运动，不能当成静默的初始化 API 自动执行。

侧装时核对基座坐标、重力方向及左右臂参数。确认负载质量、质心和惯量，保留碰撞与控制器保护。用有线直连和同网段地址，RT 使用明确的机器人 IP 与本地网卡 IP。不要让 ROS、另一个 SDK 进程和此示例同时控制同一机械臂。

SDK 初始化/断开可能重置运动队列或停止已有 SDK 运动，因此状态和计划命令也只在机器人空闲时执行。[连接与运动重置接口](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_method/)

## 读取状态

替换为现场实际 IP，以下地址仅为格式示例：

```bash
AR5_ROBOT_IP=192.168.0.160
AR5_LOCAL_IP=192.168.0.100
basicmove/build-sdk/ar5_basicmove state --robot-ip "$AR5_ROBOT_IP"
```

检查输出中的 SDK / 控制器版本、`model`、`axes=7`、`q_rad`、基座、负载以及软限位。示例只接受型号字符串含 `AR5` 且七轴的控制器。若实际命名不同，先确认 SDK 配套和机型身份，再有依据地适配检查；不要删除检查后盲试。

## 非实时 MoveAbsJ

先评估哪个关节和方向有空间；这里用第七轴 `+0.01 rad` 展示语法，不代表该方向对现场一定合适：

```bash
basicmove/build-sdk/ar5_basicmove movej --robot-ip "$AR5_ROBOT_IP" \
  --joint 7 --delta-rad 0.01 --speed-ratio 0.02
```

这会查询当前状态并打印目标，不上下电或发送运动。目标从当次七轴实测角构造，不是仿真 ready pose。`--speed-ratio 0.02` 是关节速度比例 2%，不是 `0.02 rad/s`；`MoveAbsJCommand` 的 `speed` 字段另以 mm/s 表示，本例显式设置 `jointSpeed`，避免混淆。NRT 时间轨迹由控制器规划，不保证四秒完成。

现场确认后，将型号设为刚才输出的完整字符串，从下电、空闲状态执行：

```bash
AR5_MODEL='替换为 state 输出的完整 model 字符串'
basicmove/build-sdk/ar5_basicmove movej --robot-ip "$AR5_ROBOT_IP" \
  --joint 7 --delta-rad 0.01 --speed-ratio 0.02 \
  --execute --expect-model "$AR5_MODEL"
```

程序检查每个 SDK 错误码，通过命令 ID / waypoint / reachTarget 等待完成，30 秒无完成反馈则停止。正常或异常退出均尝试停止、清队列、下电和 Idle；失败会报告错误，不自动清报警、重新上电或恢复动作。Ctrl+C 只是软件停止请求，不替代急停。

## RT 关节位置和阻抗

先生成计划，再在同一命令后追加执行参数：

```bash
basicmove/build-sdk/ar5_basicmove stream \
  --robot-ip "$AR5_ROBOT_IP" --local-ip "$AR5_LOCAL_IP" \
  --joint 7 --delta-rad 0.01 --duration-s 4
```

`stream` 采用 SDK 的 1 ms 调度、一次起终点的五次轨迹；首条命令为实测起点，结束时用 `setFinished()`。订阅 q/dq 并启用回调前同步；反馈无效、跟随偏差超过示例的 0.05 rad 或速度超过 0.1 rad/s 会请求停止。此边界只是演示约束，未覆盖碰撞、载荷、所有网络异常或硬件故障。

关节阻抗须先取得适用于该 AR5 的七轴刚度。`setJointImpedance` 单位 Nm/rad；本分支不把 xMate 的演示增益或仿真 Kp 当成 AR5 的推荐值。

```bash
# 把占位符换成已确认的七个数值；占位符本身无法通过参数检查。
AR5_STIFFNESS='K1,K2,K3,K4,K5,K6,K7'
basicmove/build-sdk/ar5_basicmove impedance \
  --robot-ip "$AR5_ROBOT_IP" --local-ip "$AR5_LOCAL_IP" \
  --joint 7 --delta-rad 0.01 --duration-s 4 --stiffness "$AR5_STIFFNESS"
```

需要执行时同样追加 `--execute --expect-model "$AR5_MODEL"`。记录不同姿态下的静态持位偏差、低幅值轨迹误差、速度、测量力矩、温度与抖动。SDK/ROS 日志里的 `1000 Hz` 配置值不等于已测得的实际周期；应在现场记录延迟和丢包，具体系统配置参考 [官方最低系统要求](https://docs.rokae.com/docs/SDK--0-7-x-AR/SDK_Intro/)。本次没有修改操作系统内核、网卡或实时权限。

## 力矩与后续训练

基础位置/阻抗链路确认后，再单独验证直接力矩。先获取本机型各轴指令力矩、总力矩和变化率限制，确认补偿及 RT 摩擦参数，参考 [CONTROL_MODES.md](CONTROL_MODES.md) 与 [官方 torque_control.cpp](https://github.com/RokaeRobot/xCoreSDK-CPP/blob/061c2fb11f360f1585aae2776a4bb713b9e7c49c/example/rt/torque_control.cpp)。本例没有提供未标定的实机力矩入口。

现有策略每 20 ms 输出目标角，不能直接按 50 Hz 往要求 1 kHz 的接口发点。在线插补器应衔接连续状态，并设目标过期停止；物理驱动线程和推理线程需分开。这些是后续另一个实验分支的设计内容，不在本次改写训练。
