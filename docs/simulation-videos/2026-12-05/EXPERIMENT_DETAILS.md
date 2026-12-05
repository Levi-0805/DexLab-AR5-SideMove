# 实验详细介绍

## 输入量和输出量的定义

Native SideMove 的 **165 维**观测由 161 维物理/任务特征和 4 维阶段 one-hot 组成。包含：26 个主动关节的位置、速度、上一位置目标；箱子位置、旋转矩阵前两列、线速度/角速度；两掌位置和朝向、接近向量；桌面位置、目标误差；托底/掌面/侧面接触、有效手指数、手桌/臂桌/机身接触；阶段时间、保持计数及推送/接收历史；插入间隙、下降量、倾转、双手插入深度、张手历史；起点、离桌高度、桌面载荷、双手托底与掌面载荷、掌间隙、yaw 误差及双拇指侧向载荷。不是图像输入。

早期力矩版本增加 **14 维伺服位置参考 + 14 维归一化已施加力矩**，因此是 **193 维**。手部特训在 165 维基础上增加 **26 维 IK 参考目标 + 1 维归一化时间**，因此是 **192 维**，阶段 one-hot 仍位于末尾。

完整任务输出 **26 维绝对关节位置命令**（14 个手臂关节 + 双手共 12 个主动手指通道），再经过具体控制器；不能把“26 维输出”解释为 26 维力矩。手部特训输出 **22 维有界残差**，其中 18 个直接通道是 14 臂 + 4 拇指，余下 4 个为左右手各 2 个长指协同系数，再解码成 26 个位置目标。

四阶段为推接、张手插入、抬升、保持。各阶段有独立 Actor/Critic；接触与成功门槛负责切换。训练使用仿真状态和接触测量，真机传感/接触估计、摩擦辨识和部署接口尚未验收。手部教师只覆盖 Lift/Hold，它不会自动教会前两阶段如何取得可保持的抓握。

## 版本与训练轮次

按历史命名保留 v1=GPU5 初次实验、v2=GPU6 第一轮（后迁 GPU5）、v3=GPU6 Ultra、v4=扩大初始位置范围。某段视频文件名中的 GPU 号不能作为唯一实验归属。v4 的轮次从自己的实验重新计数，不能与 v3 直接相加；各阶段 BC 梯度步也不等于 PPO 更新轮次。

此前发布的 [8300 轮训练快照](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/tag/sidemove-local4060-snapshot-20261205) 包含恢复训练所需完整 checkpoint 和运行输入；日志最后到 8311，但保存的权重是 8300。其扩域开发结果 115/128、原域 251/256。本目录最新可核验的扩域视频是 **6550** 轮，不能替代 8300 轮新回放。

## 本次缺项

- v1 / GPU5 初次实验没有找到可归属的视频或本地可用 checkpoint；未借用其他版本充当。
- 本机内核 NVIDIA 模块 580.178.04 与用户态库 580.196 不匹配，NVML 初始化失败，PyTorch CUDA 不可用。本次完成已有实录的核验和发布，没有新运行 GPU 物理评估、没有重启或改动训练进程。
- 未给每个探索分支制造录像；未记录的试验保留为缺项。全部片段均为仿真，不能当作 sim2real 已完成。


视频帧率 fps 只表示播放采样，不等于策略或物理频率。除明确列出的 CPU 文件验证，本文所有效果来自配套历史评估，不是本次新成绩。

<a id="sidemove-v2-torque-retest"></a>
## 早期 SideMove / v2 力矩策略复测

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v2-torque-retest.mp4) · [视频/评估收据](evidence/sidemove-v2-torque-retest.json)

![三时刻预览](previews/sidemove-v2-torque-retest.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 193 |
| 输出维度 | 26 |
| 策略 | 四套独立 Actor/Critic，MLP 512–256–128；视频使用后续 BC 初始化策略，保留 Push，监督拟合 Insert/Lift/Hold。 |
| 控制方式 | 26 个归一化绝对关节位置目标（14 臂 + 12 手）；臂经限速位置参考及主机显式 PD 转换为力矩，裸臂重力补偿；手用位置驱动。策略本身不直接输出力矩。 |
| 控制频率 | 策略 50 Hz；臂伺服及物理 1000 Hz |
| 训练轮次与设置 | 父模型 1700 轮；新阶段各 12000 次 BC 梯度更新。initialized.pt 没有 PPO iteration 字段，不能用主运行最后轮次给该视频命名。 |
| 效果 | 两条开发案例单环境重新执行，均只完成 Push，未完成 Insert/Lift/Hold。此前某开发案例成功不能覆盖本次失败。 |
| 适用范围 | v2 / GPU6 第一轮后迁回 GPU5 的后续修复尝试；不是 v1 / GPU5 初次实验。 |
| 播放 | 原时间轴；约 16.67 fps 的视频帧率不等于控制频率。 |

文件：1280×560，16.67 fps，完整解码 284 帧，17.04 秒。SHA-256：`b69f08be2a189a26d5c339f4ee558304dbe85d4cb5f6bcb85ed5010226696396`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/sidemove-v2-torque-retest-checkpoint.json)。

<a id="sidemove-v3-ultra-u5073"></a>
## SideMove v3 Ultra / 5073 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073.mp4) · [视频/评估收据](evidence/sidemove-v3-ultra-u5073.json)

![三时刻预览](previews/sidemove-v3-ultra-u5073.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 165 |
| 输出维度 | 26 |
| 策略 | 四阶段独立 PPO Actor/Critic，每套 MLP 512–256–128；先用分支相容的监督初始化，再训练 Lift/Hold；已有 Push/Insert 保留。回放用确定性均值。 |
| 控制方式 | 26 个绝对关节位置目标：14 臂 + 12 手；原生隐式位置 PD，裸臂重力补偿。物理门槛决定阶段切换。 |
| 控制频率 | 策略 50 Hz；物理/原生位置驱动 200 Hz |
| 训练轮次与设置 | 累计 5073 轮（3323 + 恢复训练 1750）；4096 环境，rollout 64，minibatch 8192，3 epochs。 |
| 效果 | 该视频对应本地开发全链 61/64 = 95.3125%；简版选 1 成功 + 1 失败，合集选 5 成功 + 3 失败。选片比例不等于评估成功率。 |
| 适用范围 | 窄起点域的完整 Push→Insert→Lift→Hold；strict_stage4_palms=false，不等同后续严格全手支撑目标。 |
| 播放 | 原时间轴，约 16.67 fps；以片内仿真时间标识为准。 |

文件：768×688，16.67 fps，完整解码 255 帧，15.30 秒。SHA-256：`ef11be3ccd2e1b828e832035a0285b45ec378b1759795b57978c9f8479790be8`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/sidemove-v3-ultra-u5073-checkpoint.json)。

<a id="sidemove-v3-ultra-u5073-eight-cases"></a>
## SideMove v3 Ultra / 5 成功 3 失败合集

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073-eight-cases.mp4) · [视频/评估收据](evidence/sidemove-v3-ultra-u5073-eight-cases.json)

![三时刻预览](previews/sidemove-v3-ultra-u5073-eight-cases.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 165 |
| 输出维度 | 26 |
| 策略 | 四阶段独立 PPO Actor/Critic，每套 MLP 512–256–128；先用分支相容的监督初始化，再训练 Lift/Hold；已有 Push/Insert 保留。回放用确定性均值。 |
| 控制方式 | 26 个绝对关节位置目标：14 臂 + 12 手；原生隐式位置 PD，裸臂重力补偿。物理门槛决定阶段切换。 |
| 控制频率 | 策略 50 Hz；物理/原生位置驱动 200 Hz |
| 训练轮次与设置 | 累计 5073 轮（3323 + 恢复训练 1750）；4096 环境，rollout 64，minibatch 8192，3 epochs。 |
| 效果 | 该视频对应本地开发全链 61/64 = 95.3125%；简版选 1 成功 + 1 失败，合集选 5 成功 + 3 失败。选片比例不等于评估成功率。 |
| 适用范围 | 窄起点域的完整 Push→Insert→Lift→Hold；strict_stage4_palms=false，不等同后续严格全手支撑目标。 |
| 播放 | 原时间轴，约 16.67 fps；以片内仿真时间标识为准。 |

文件：768×688，16.67 fps，完整解码 1124 帧，67.43 秒。SHA-256：`3688fcd0f55660861a0ec1c1e649b8a1ad1ccf618c71c176d544b03c75edf469`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/sidemove-v3-ultra-u5073-eight-cases-checkpoint.json)。

<a id="sidemove-v4-expanded-u1400"></a>
## SideMove v4 扩大起点范围 / 1400 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u1400.mp4) · [视频/评估收据](evidence/sidemove-v4-expanded-u1400.json)

![三时刻预览](previews/sidemove-v4-expanded-u1400.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 165 |
| 输出维度 | 26 |
| 策略 | 继承 v3 第 5073 轮，重建优化器；四阶段独立 PPO，MLP 512–256–128；按完整流程成功率和初态覆盖率扩展课程。 |
| 控制方式 | 26 个绝对关节位置目标，原生隐式位置 PD + 裸臂重力补偿；视频包含连续待机接近与四阶段操作。 |
| 控制频率 | 策略 50 Hz；物理/原生位置驱动 200 Hz |
| 训练轮次与设置 | v4 自己的第 1400 轮；512 环境 × 64 步，minibatch 4096，3 epochs；45,875,200 个样本。 |
| 效果 | 等级 5 开发评估 114/128 = 89.0625%；等级 6 为 110/128 = 85.9375%。视频保留精选成功与失败。 |
| 适用范围 | 箱子起点 X/Y 与水平支撑高度、yaw 的扩域；不是任意 XYZ/RPY，更不是移动底盘搬运。 |
| 播放 | 2 倍速；视频角标与原始说明保留。 |

文件：1280×800，20 fps，完整解码 1693 帧，84.65 秒。SHA-256：`59576285b763599ab335fbabbc638656ddebcdad9206993914d01bd70656c83d`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/sidemove-v4-expanded-u1400-checkpoint.json)。

<a id="sidemove-v4-expanded-u6550"></a>
## SideMove v4 扩大起点范围 / 6550 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u6550.mp4) · [视频/评估收据](evidence/sidemove-v4-expanded-u6550.json)

![三时刻预览](previews/sidemove-v4-expanded-u6550.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 165 |
| 输出维度 | 26 |
| 策略 | 四阶段独立 PPO，MLP 512–256–128；沿用 Native V4 位置范围课程与原域回归检查。 |
| 控制方式 | 26 个绝对关节位置目标，原生隐式位置 PD + 裸臂重力补偿；尚未合入全手教师。 |
| 控制频率 | 策略 50 Hz；物理/原生位置驱动 200 Hz |
| 训练轮次与设置 | 视频权重第 6550 轮；当时 512 环境 × 64 步，minibatch 4096，3 epochs；214,630,400 个样本。 |
| 效果 | 视频对应等级 5 为 124/128 = 96.875%；等级 6 为 115/128 = 89.84375%。之后迁移本机的 8300 轮权重是另一快照。 |
| 适用范围 | 等级 5：X/Y 各 ±5 cm；等级 6：各 ±7.5 cm；支撑高度 ±2 cm，yaw ±10°。不能据此声称全部目标范围已经通过。 |
| 播放 | 2 倍速；精选 6 成功 + 1 失败，不是随机总体样本。 |

文件：1280×800，20 fps，完整解码 1548 帧，77.40 秒。SHA-256：`1d45f24b26ec558329ac636ca8b224a07b824390bf6a490aaab12175e20aa9da`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/sidemove-v4-expanded-u6550-checkpoint.json)。

<a id="hand-fourfinger-u1500"></a>
## 手部特训 / 四指慢速抬升保持 / 1500 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-fourfinger-u1500.mp4) · [视频/评估收据](evidence/hand-fourfinger-u1500.json)

![三时刻预览](previews/hand-fourfinger-u1500.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 192 |
| 输出维度 | 22 |
| 策略 | 预抓稳状态上的残差 PPO；四套网络保留，但有效训练 Lift/Hold 两阶段。每套 MLP 512–256–128。IK 提供 6 cm / 3 s 平滑抬升参考。 |
| 控制方式 | 22 个残差参数：14 臂 + 4 拇指直接通道 + 双手各 2 个四指协同系数；解码为 26 个位置目标。臂/拇指残差幅度 0.06 rad，四指协同 0.08；原生隐式 PD + 裸臂重力补偿。 |
| 控制频率 | 策略 50 Hz；物理/位置驱动 200 Hz |
| 训练轮次与设置 | 1500 轮；512 环境，rollout 64，minibatch 4096，3 epochs。 |
| 效果 | 服务器确定性 Lift/Hold 512/512，本地复测 32/32；视频两个种子各选第一 lane。箱子速度 P95 约 0.05275 m/s，但视频起步峰值约 0.236 m/s，不能称全程慢速门槛已解决。 |
| 适用范围 | 两个已抓稳且已离桌的种子，来自一个箱子起点；验证追加抬升和四指保持，不验证推接、插入或抓取获取。 |
| 播放 | 1 倍速，末帧停留便于查看结果。 |

文件：1920×720，25 fps，完整解码 376 帧，15.04 秒。SHA-256：`f0bfa5b5a058565d1bf99927402117bd371ee5d1b6df9c2ca308a23be22e438f`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/hand-fourfinger-u1500-checkpoint.json)。

<a id="hand-wholehand-u1050"></a>
## 手部特训 / 全手及拇指侧面支撑 / 1050 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-wholehand-u1050.mp4) · [视频/评估收据](evidence/hand-wholehand-u1050.json)

![三时刻预览](previews/hand-wholehand-u1050.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 192 |
| 输出维度 | 22 |
| 策略 | 从四指 1500 轮迁移 Actor 隐层，残差头归零，重新训练 Critic/优化器；增加拇指末端侧向真实接触目标。IK 参考 + 残差 PPO，MLP 512–256–128。 |
| 控制方式 | 22 维残差解码为 26 个位置目标；直接通道残差 0.04 rad、四指协同 0.06；加入起步渐变、速度及目标增量变化限制。原生隐式 PD + 裸臂重力补偿。 |
| 控制频率 | 策略 50 Hz；物理/位置驱动 200 Hz |
| 训练轮次与设置 | 本视频第 1050 轮；512 环境，rollout 64，minibatch 4096，3 epochs。后来 1100 轮是不同检查点，不混用结果。 |
| 效果 | 1050 轮服务器确定性 Lift/Hold 512/512；带探索噪声仅 205/512 = 40.039%。本地视频复测 16/16。随机策略速度峰值约 0.299 m/s，尚未通过完整教师就绪门槛。 |
| 适用范围 | 一个来源箱子姿态、两个实测预抓握种子；两手四长指托底 + 拇指末端侧向支撑。不是完整搬箱或广域泛化。 |
| 播放 | 1 倍速，包含双手近景和实际接触读数。 |

文件：1920×720，25 fps，完整解码 376 帧，15.04 秒。SHA-256：`c291af39aa542a8049a64c793a409d792407935a3f243c7f168a78f7576d249b`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](evidence/hand-wholehand-u1050-checkpoint.json)。

<a id="sidemove-wholehand-merged-u1500"></a>
## RL 整合手部搬箱 / 1500 轮诊断

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-wholehand-merged-u1500.mp4) · [视频/评估收据](evidence/sidemove-wholehand-merged-u1500.json)

![三时刻预览](previews/sidemove-wholehand-merged-u1500.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 165 |
| 输出维度 | 26（Lift/Hold 有效自由度 22） |
| 策略 | 实验性四阶段 PPO 整合：仅迁移/拟合 Lift/Hold 手部输出，Push/Insert 与手臂保留父策略初始化，后续四阶段共同更新。四套 Actor/Critic，MLP 512–256–128。 |
| 控制方式 | 26 个位置命令；Lift/Hold 长指输出受双手各二维协同约束。原生隐式 PD + 裸臂重力补偿，阶段之间保持连续物理状态。 |
| 控制频率 | 策略 50 Hz；物理/位置驱动 200 Hz |
| 训练轮次与设置 | 视频来自第 1500 轮；本次只核对已保存视频收据及该实验训练器定义，没有把服务器 checkpoint 本体重新下载或运行。 |
| 效果 | 预先选定原域 holdout 第 234 个案例，完成阶段 [1,1,0,0]，Lift timeout；图像中箱子离桌不代表严格四指/拇指条件已成立。 |
| 适用范围 | 视频采用 32/8 solver 迭代设置，收据保留这一条件。属于失败诊断；不能宣称教师已经改善全链表现。 |
| 播放 | 1 倍速；整体视角 + 双手近景。 |

文件：1920×720，25 fps，完整解码 557 帧，22.28 秒。SHA-256：`1683c47f88dcf5e9fff82347585d97deefcf75d6bcf5023e223b2e4d40fe14f8`。

网络接口来自该实验训练器的明确定义；本次没有本地重新读取此服务器 checkpoint。视频收据中的 checkpoint SHA-256 保留供交接核对。


## 源码阅读与重录入口

[本次保存的接口和录制源码](sources/index.json) 记录了原路径、归档路径与 SHA-256。这些文件用于解释接口，不构成独立运行环境；重录需回到对应完整项目，恢复与 checkpoint 匹配的模型资产、reset bank 和训练源码。源目录仍保留原始文件。

四指和全手原项目：`/home/aaa/workspace/DexLab-SideMove-Robust-v4`。分别使用 `scripts/side_move/render_fourfinger_slow.py` 与 `scripts/side_move/render_wholehand_warmup_video.py`；必填 `--checkpoint`、`--output`、`--video`，并指定 `--headless --device cuda:0`。脚本会校验训练源码和模型资产，不能为了通过检查而删掉断言。

当前 SideMove 8300 权重与运行输入已在前一个训练 Release 中发布，恢复方法见仓库 `experiments/sidemove-local4060-20261205/README.md`；这并不意味着 8300 轮已录制新视频。整合版 1500 的视频收据和 solver 条件单独保存。
