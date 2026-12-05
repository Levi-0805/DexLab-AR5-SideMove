# AR5/B06 强化学习实验统一交接文档

更新：2026-12-05T21:31:16.099683+08:00。本文同时发布在 Levi-0805 的 DexGym 和 DexLab-AR5-SideMove 两个私有仓库。账号需具备仓库访问权限。

## 当前交付与接续状态

已归档 13 段原始 MP4，共 9638 帧、约 7 分 22 秒。视频全部完整解码、人工查看代表帧，并核对 GitHub 的文件大小和 SHA-256。输入输出、策略、控制方式、频率、训练轮次、结果及适用范围集中写在本文后半部分。

本轮新增的是独立续训/录制目录、通过哈希检查的接续模型和等待任务；截至本文更新时间，**没有新 GPU 物理 rollout、没有新增 PPO 更新、没有新增录制视频**。原来 13 段视频仍是已核验的历史实录。不能因为任务启动或文件发布而宣称训练已经恢复。

| 项目 | 已有证据 | 本轮动作 | 当前状态 |
|---|---|---|---|
| SideMove Native V4 | checkpoint 8300；日志到 8311；扩域 115/128、原域 251/256 | 准备独立运行副本，核对 84 个训练源码文件，配置先录制再续训 | 自动等待 GPU；目标 9000，实际训练尚未开始 |
| Ultra/扩域代表视频 | 5073、1400、6550 轮实录 | 已上传并保存失败案例、倍速与收据 | 可下载；6550 视频不代表 8300 新评估 |
| 四指特训 | 第 1500 轮、确定性 512/512 | 已上传视频、接口和控制说明 | 局部 Lift/Hold 已有代表视频；速度峰值问题保留 |
| 全手/拇指教师 | 视频 1050；确定性 512/512，随机 205/512 | 已上传视频及教师范围 | 随机稳定性门槛未过，不能宣称完成全流程教师 |
| 整合手部搬箱 | 第 1500 轮代表案例 Lift timeout | 已上传完整动作与失败诊断 | 本轮无法访问服务器，未新启动续训 |
| 4 Hz Goal Reaching | 300 轮完成；冻结开发集 1024/1024 | 已上传 6 个代表目标视频和详细说明 | 当前任务开发目标已达成；无需仅因其他任务失败而盲目重复训练 |
| 低频六阶段搬箱 r4 | 最后本地服务器记录 12月3日第47轮；初始课程评估512/512 | 准备服务器状态查询 | 队列只读，查询未提交；当前服务器训练状态未知 |
| v1/GPU5 初次实验 | 缺少可归属视频和本地 checkpoint | 检查本地归档 | 需要原模型和配套环境，不能从其他版本冒充恢复 |
| IK贴桌翻箱/装配检查 | 对应物理记录与原始视频 | 已归档 | 脚本/IK实验，无 RL 训练轮次 |

## 两个阻塞及影响

1. 宿主 `nvidia-smi` 返回 driver/library version mismatch；内核模块 580.178.04，用户态 NVML 580.196。接续任务内部 GPU 探测同样失败。现有软件包索引只列出 580.196.07，未找到本地可直接使用的匹配旧库。未改动系统驱动或重启机器。
2. 已有服务器桥的队列 `/home/aaa/workspace/sidemove_v4_operations/queue` 在本会话为只读。本轮提交只读状态查询时返回 `Errno 30: Read-only file system`。没有将查询当作已提交，也没有据旧记录判断服务器训练已停。恢复服务器通道后，应先查 GPU、进程、最新 checkpoint、错误和资格门槛，再决定是否续训，避免重复任务。

无法录制是基础设施问题时，需要先修复 GPU；继续训练也依赖同一 GPU，不能通过反复重启训练解决。当前已启动的是等待控制器，而非训练进程。

## 已准备的自动接续任务

本地独立目录：`/home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove`。

- `Ultra/`：冻结训练源码与物理输入，原工作区保留。
- `outputs/robust-native-v4/latest.pt`：8300 轮完整 checkpoint；SHA-256 `42b93eb0e9fe84b22d13febeaa035cbfb4b1913b13773e955b4e9fb0641378c5`。
- `recording/model.pt`：同一权重的录制副本。
- `recording/capture.py`：恢复原生物理，记录等级5/6开发案例与实际状态；开发选片不能当作独立最终验收。
- `recording/render.py`：以记录状态渲染相机视角，输出 `recording/sidemove-v4-u8300.mp4` 和 JSON。
- `continue_pipeline.py`：带独占锁的控制器，等待 GPU 驱动及至少6200 MiB空闲显存，先录制，随后恢复原 PPO 到9000轮；训练与录制均有时限。等待上限24小时。
- `pipeline-status.json`：真实执行状态；`resume-preflight.json`：已通过的源码/模型检查。

截至归档，状态为 **waiting_for_gpu_driver**，`actual_training_started=false`。运行在本次工具会话中；会话若被终止，不能保证后台继续存活。重新启动前应检查状态更新时间和锁，重复启动会被锁拒绝。

恢复运行环境后可手动启动（无需修改原训练源码）：

```bash
python3 /home/aaa/桌面/训练GitHub发布_20261205/接续工作/sidemove/continue_pipeline.py
```

需停止这个独立任务时，在该独立目录创建 `STOP` 文件；它只管理自己启动的子进程。录制失败会留下日志，仍可在 GPU 可用时尝试原配置续训。任何子进程退出异常、24小时等待超时或训练未到目标，都记录为需要检查，不能记为训练完成。

恢复配置：4096环境、minibatch8192、每轮64步、3 epochs、每50轮评估；165维输入、26维输出、50Hz策略、200Hz物理。恢复模型、优化器、课程、replay与随机数状态；物理episode重新初始化。保持完整流程>90%、旧域回归和初态覆盖门槛，不降低成功定义。

自动任务的当前范围是录制与续训，**没有自动上传未来产物的后台服务**。新视频生成后应核验模型轮次、完整解码、实际成功/失败、倍速和SHA-256，再作为新附件发布；新权重同样必须先确认保存轮次与评估结果。现有 GitHub 视频不能据未来任务计划改写成新成果。

## 服务器实验恢复顺序

1. 恢复已有桥的可写任务通道，或提供经过授权的服务器执行通道；先做状态查询，禁止重复启动尚在运行的实验。
2. 搬箱 r4：取回最新有效 checkpoint、manifest、完整生成 USD、训练/评估与 PhysX 警告记录。早期 contact-buffer 溢出失效结果不能作为恢复父模型；保留修复后的来源校验与接触丢失检查。
3. 整合手部任务：定位当前有效分支及权重，区分原1500轮实验与后续抓握获取/求解器诊断分支；先比较同条件全链与手部接触指标，再决定修改奖励或接续。不能把准备抓稳种子的成绩当作完整抓取能力。
4. v1 历史实验：取得可归属 checkpoint、训练源码和资产后补录历史诊断；若要新训，另建有明确输入输出与目标的实验，不能声称是精确恢复丢失的权重。

## 下载与文件位置

| 内容 | 地址 |
|---|---|
| SideMove及手部8段视频 | https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/tag/simulation-videos-20261205 |
| Goal Reaching、IK及装配5段视频 | https://github.com/Levi-0805/DexGym/releases/tag/simulation-videos-20261205-r2 |
| SideMove8300完整权重及运行输入 | https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/tag/sidemove-local4060-snapshot-20261205 |
| 搬箱r4代码与已有审计记录 | https://github.com/Levi-0805/DexGym/releases/tag/ar5b06-boxcarry-r4-snapshot-20261205 |

视频Release中有 `SHA256SUMS`，下载后运行 `sha256sum -c SHA256SUMS`。对应仓库根 README 也有视频索引。只有 SideMove8300 Release 包含其完整恢复权重和运行输入；r4 Release不包含服务器checkpoint/USD。

## 验收与后续记录要求

- 视频：保留失败、选择规则、策略轮次、模型哈希、时间轴和倍速；相机状态回放不属于一次新的物理评估。
- 训练：以完成的PPO更新、保存权重和评估收据为依据；训练探索成功率、初始化覆盖率、条件成功率与全链成功率分别记录。
- 对目前未过关任务，以完整流程/严格接触/速度门槛评估；不能只追求轮次增长。
- 1000Hz参考生成、100Hz命令、50/4Hz策略和200/240/1000Hz物理必须注明属于哪个实验。仿真循环频率不等于已验证真机SDK通信频率。
- 所有当前结果属于仿真；尚无本项目真机sim2real最终验收。

以下保留逐项详细技术介绍，集中说明输入、输出、策略、控制和效果。



## DexLab-AR5-SideMove 逐项技术说明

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

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v2-torque-retest.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v2-torque-retest.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-v2-torque-retest.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v2-torque-retest-checkpoint.json)。

<a id="sidemove-v3-ultra-u5073"></a>
## SideMove v3 Ultra / 5073 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v3-ultra-u5073.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-v3-ultra-u5073.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v3-ultra-u5073-checkpoint.json)。

<a id="sidemove-v3-ultra-u5073-eight-cases"></a>
## SideMove v3 Ultra / 5 成功 3 失败合集

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073-eight-cases.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v3-ultra-u5073-eight-cases.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-v3-ultra-u5073-eight-cases.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v3-ultra-u5073-eight-cases-checkpoint.json)。

<a id="sidemove-v4-expanded-u1400"></a>
## SideMove v4 扩大起点范围 / 1400 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u1400.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v4-expanded-u1400.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-v4-expanded-u1400.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v4-expanded-u1400-checkpoint.json)。

<a id="sidemove-v4-expanded-u6550"></a>
## SideMove v4 扩大起点范围 / 6550 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u6550.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v4-expanded-u6550.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-v4-expanded-u6550.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-v4-expanded-u6550-checkpoint.json)。

<a id="hand-fourfinger-u1500"></a>
## 手部特训 / 四指慢速抬升保持 / 1500 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-fourfinger-u1500.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/hand-fourfinger-u1500.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/hand-fourfinger-u1500.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/hand-fourfinger-u1500-checkpoint.json)。

<a id="hand-wholehand-u1050"></a>
## 手部特训 / 全手及拇指侧面支撑 / 1050 轮

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-wholehand-u1050.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/hand-wholehand-u1050.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/hand-wholehand-u1050.jpg)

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

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/hand-wholehand-u1050-checkpoint.json)。

<a id="sidemove-wholehand-merged-u1500"></a>
## RL 整合手部搬箱 / 1500 轮诊断

[原始 MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-wholehand-merged-u1500.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/evidence/sidemove-wholehand-merged-u1500.json)

![三时刻预览](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/previews/sidemove-wholehand-merged-u1500.jpg)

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

[本次保存的接口和录制源码](https://github.com/Levi-0805/DexLab-AR5-SideMove/blob/simulation-videos-20261205/docs/simulation-videos/2026-12-05/sources/index.json) 记录了原路径、归档路径与 SHA-256。这些文件用于解释接口，不构成独立运行环境；重录需回到对应完整项目，恢复与 checkpoint 匹配的模型资产、reset bank 和训练源码。源目录仍保留原始文件。

四指和全手原项目：`/home/aaa/workspace/DexLab-SideMove-Robust-v4`。分别使用 `scripts/side_move/render_fourfinger_slow.py` 与 `scripts/side_move/render_wholehand_warmup_video.py`；必填 `--checkpoint`、`--output`、`--video`，并指定 `--headless --device cuda:0`。脚本会校验训练源码和模型资产，不能为了通过检查而删掉断言。

当前 SideMove 8300 权重与运行输入已在前一个训练 Release 中发布，恢复方法见仓库 `experiments/sidemove-local4060-20261205/README.md`；这并不意味着 8300 轮已录制新视频。整合版 1500 的视频收据和 solver 条件单独保存。


## DexGym 逐项技术说明

## Goal Reaching 的输入、输出与控制链

单帧 59 维：双臂 14 个归一化关节角 + 14 个关节速度 + 活动掌心目标位置误差 3 + 姿态误差 3 + 活动臂位置参考跟踪差 7 + 参考速度 7 + 上一次动作 7 + 左右臂标识 2 + 剩余时间 1 + 成功保持进度 1。拼接当前帧与上一帧，得到 **118 维**。输入没有相机图像，也没有箱子状态。

Actor 输出 7 个高斯潜变量，确定性执行取均值后 tanh，映射到活动手臂的 ±0.2 rad/s 速度。1 ms 参考生成器限速度、加速度和跟踪滞后，仿真以 200 Hz 执行位置 PD 及完整装配重力补偿。**4 Hz、1000 Hz、200 Hz 分别是策略决策、参考数值生成和物理执行频率。** 六例左右臂轮流工作，不是双臂协同策略。

## 其他低频搬箱实验（当前没有视频）

[低频搬箱 r4](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/ar5b06_lowfreq_boxcarry_r4.md) 是独立任务：接近→抓握→抬升→搬运→放置→释放退回。输入 **328 维 = 当前 164 + 上一帧 164**，包含 26 主动关节的角度/速度/参考跟踪差/参考速度/上次动作、双掌目标误差、箱子相对起点和目标的位置、箱子姿态、六阶段标识、剩余时间、保持进度、观测位移变化与竖直度；摩擦和执行误差参数不直接提供给策略。

输出 **26 维速度残差**（14 臂 + 12 手），叠加几何分阶段名义速度，再经限速/限加速度位置参考进入位置驱动。策略 **4 Hz**，位置命令 **100 Hz**，物理 **200 Hz**；Actor/Critic 为 256–256–128，8192 环境、minibatch 8192。最后本地服务器记录是 2026-12-03 完成第 47 轮、课程 level 1；第 45 轮初始课程评估 512/512，不能推断最终鲁棒性通过。

服务器上的 r4 checkpoint 和生成的 USD 未取得，本地也没有对应实录。因此这里明确列为**待补录**，不拿无物体 Goal Reaching 或 50 Hz SideMove 的录像代替。

## 本次状态

本机当前 NVIDIA 内核模块 580.178.04 与用户态库 580.196 不匹配，NVML 初始化失败、PyTorch CUDA 不可用。本次核验与发布已有真实仿真录像，没有新 GPU rollout，没有修改训练或驱动。所有实验均未完成真机部署验证。


视频帧率 fps 只表示播放采样，不等于策略或物理频率。除明确列出的 CPU 文件验证，本文所有效果来自配套历史评估，不是本次新成绩。

<a id="goal-reaching-4hz-u300"></a>
## 4 Hz 慢速 Goal Reaching / 300 轮

[原始 MP4](https://github.com/Levi-0805/DexGym/releases/download/simulation-videos-20261205-r2/goal-reaching-4hz-u300.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/goal-reaching-4hz-u300.json)

![三时刻预览](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/previews/goal-reaching-4hz-u300.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 118（当前 59 + 上一帧 59） |
| 输出维度 | 7 |
| 策略 | 单个共享左右臂策略；独立 Actor/Critic，MLP 256–256–128、ELU；PPO。推理使用 tanh(mean)，每个环境只活动一侧手臂。 |
| 控制方式 | 7 个活动手臂关节速度，tanh 后限幅 ±0.2 rad/s；经限加速度、限跟踪滞后的 1 ms 位置参考生成器，进入原生位置 PD，并补偿整臂、手和法兰重力。另一臂保持准备姿态，手指固定张开。 |
| 控制频率 | 策略 4 Hz；位置参考生成器 1000 Hz；物理/驱动应用 200 Hz。1000 Hz 是参考数值更新，不代表已经实机 1 kHz 通讯。 |
| 训练轮次与设置 | 300 轮后自动结束；8192 环境，rollout 32，minibatch 8192，每轮最多 5 epochs；78,643,200 个样本。 |
| 效果 | 第 100/200/300 轮同一冻结开发目标集均 1024/1024；最终位置误差中位数约 0.84 mm。视频左右臂各三例，6/6 成功，终态位置误差约 0.69–1.03 mm。 |
| 适用范围 | 固定准备姿态，目标 XYZ 各 ±30 mm，固定目标朝向，无物体和抓取；成功需 ≤10 mm、≤3°、活动臂最大关节速度 ≤0.03 rad/s 并持续 1 s。 |
| 播放 | 1 倍速；目标/TCP 屏幕标记是后处理注释，未修改运动。 |

文件：1600×900，25 fps，完整解码 857 帧，34.28 秒。SHA-256：`47265b8ad8f60bbe4508a8383d09133fa19d71f9634c98d2cbd1355644e1784d`。

本地 checkpoint 已读取，网络权重形状与收据中的模型 SHA-256 已核对：[模型与训练配置](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/goal-reaching-4hz-u300-checkpoint.json)。

<a id="ar5b06-home-to-zero"></a>
## 整机位置控制 / Home 到零位

[原始 MP4](https://github.com/Levi-0805/DexGym/releases/download/simulation-videos-20261205-r2/ar5b06-home-to-zero.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/ar5b06-home-to-zero.json)

![三时刻预览](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/previews/ar5b06-home-to-zero.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 时间进度 + 14 关节角度/速度反馈；无 RL 观测向量 |
| 输出维度 | 14 个臂位置目标；手保持张开 |
| 策略 | 预设五次平滑插值，不是学习策略。 |
| 控制方式 | 拟合的原生位置 PD；速度目标与前馈力矩均为零，重力开启，不开重力补偿。 |
| 控制频率 | 物理/PD 200 Hz；视频 25 fps；PD 设计自然频率 3 Hz 不是策略频率。 |
| 训练轮次与设置 | 不适用；home 保持 1 s，插值 8 s，零位保持 2 s。 |
| 效果 | 末态 J7 左约 −8.87°、右约 +8.86°，展示载荷重力引起的静态跟踪误差；双腕镜像距离最大 13.0 mm。 |
| 适用范围 | 固定底座装配与控制检查，不是已训练策略评估。 |
| 播放 | 1 倍速。 |

文件：1600×736，25 fps，完整解码 276 帧，11.04 秒。SHA-256：`1775ac62bac1949d03f6604a032d3c6fa8066084dc59a4a592005bc67b4fa88c`。

<a id="ar5b06-hand-closeup"></a>
## B06 手指关节运动特写

[原始 MP4](https://github.com/Levi-0805/DexGym/releases/download/simulation-videos-20261205-r2/ar5b06-hand-closeup.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/ar5b06-hand-closeup.json)

![三时刻预览](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/previews/ar5b06-hand-closeup.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 预设开合时间表；无 RL 观测向量 |
| 输出维度 | 左右手关节位置目标及 mimic 联动 |
| 策略 | 开→屈曲→张开脚本。 |
| 控制方式 | 原生关节位置驱动；显示手指和法兰几何。 |
| 控制频率 | 视频 25 fps；该片没有单独保存控制频率收据，不把视频 fps 当作控制 Hz。 |
| 训练轮次与设置 | 不适用。 |
| 效果 | 12 s 手部近景，检查运动方向、联动和外观；未由该片证明物体接触承载。 |
| 适用范围 | 模型控制演示，没有学习模型/策略输入输出维度。 |
| 播放 | 1 倍速。 |

文件：1280×720，25 fps，完整解码 300 帧，12.00 秒。SHA-256：`a7bfbf48486d5842463c1763b47250cfa19abe1f7dc15f0caa41e07a9aa60f86`。

<a id="ar5b06-motion-review"></a>
## 整机运动与关节检查

[原始 MP4](https://github.com/Levi-0805/DexGym/releases/download/simulation-videos-20261205-r2/ar5b06-motion-review.mp4) · [视频/评估收据](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/ar5b06-motion-review.json)

![三时刻预览](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/previews/ar5b06-motion-review.jpg)

| 项目 | 说明 |
|---|---|
| 输入维度 | 预设动作阶段和时间；无 RL 观测向量 |
| 输出维度 | 手部及升降关节位置目标、底盘车轮速度目标 |
| 策略 | 左手、右手、升降、行驶四段脚本。 |
| 控制方式 | 关节位置目标 + 车轮速度驱动；原报告注明未通过直接写根位姿移动底盘。 |
| 控制频率 | 视频 25 fps；原报告未单列控制/物理频率。 |
| 训练轮次与设置 | 不适用；26 s 演示。 |
| 效果 | 原报告检查 32 个手部关节均运动、升降行程、底盘前进与转向。 |
| 适用范围 | 移动底盘装配版本的模型检查，与固定底座 AR5/B06 RL 任务不同。 |
| 播放 | 1 倍速。 |

文件：1280×720，25 fps，完整解码 650 帧，26.00 秒。SHA-256：`3725552d5f23fd9393e2d9e8c7f034c6cb502f22c075b3fbeee947afcb999460`。


## 源码阅读与重录入口

[本次保存的接口和录制源码](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/sources/index.json) 记录了原路径、归档路径与 SHA-256。这些文件用于解释接口，不构成独立运行环境；重录需回到对应完整项目，恢复与 checkpoint 匹配的模型资产、reset bank 和训练源码。源目录仍保留原始文件。

Goal Reaching 原项目：`/home/aaa/workspace/AR5B06-LowFreq-Reach-20261202`。重录入口：

```bash
cd /home/aaa/workspace/AR5B06-LowFreq-Reach-20261202
python scripts/render_lowfreq_policy.py \
  --checkpoint outputs/train/latest.pt \
  --output /tmp/ar5b06-goal-replay \
  --cases 6 --headless --device cuda:0
```

此命令需可用的 Isaac Lab 5.0 / Isaac Sim 环境及匹配资产，本次未执行。当前本地权重已核对是第 300 轮。视频包含的屏幕标记还需原项目注释后处理，物理回放与注释处理必须分开记录。

<a id="ik-table-supported-box-flip"></a>
## IK／接触反馈双臂贴桌翻箱

[原始 MP4](https://github.com/Levi-0805/DexGym/releases/download/simulation-videos-20261205-r2/ik-table-supported-box-flip.mp4) · [完整原始仿真记录](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/ik-table-supported-box-flip.json) · [历史视频验收](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/evidence/ik-table-supported-box-flip-historical-video-check.json)

![三个时刻](https://github.com/Levi-0805/DexGym/blob/simulation-videos-20261205-r2/docs/simulation-videos/2026-12-05/previews/ik-table-supported-box-flip.jpg)

环境 95 维观测为 26 个归一化关节位置 + 26 个关节速度 + 13 维箱体根状态 + 4 维目标四元数 + 26 维上次 action。本片录制脚本启用手动目标模式，向 `env.step` 传零 action，实际位置目标由 IK 参考和接触反馈生成，因此不能把它描述为 95→26 的已训练 RL 策略。

- **输入量**：环境接口 95；本片不用学习策略
- **输出量**：手动生成 26 个关节位置目标；RL action 槽为零
- **策略**：IK 几何参考轨迹 + 手箱接触/压紧和落座反馈，无训练模型。
- **控制方式**：14 臂 + 12 手的位置目标进入原生位置驱动并加重力补偿，每物理步约束驱动与重力前馈之和不超原始力矩预算。箱子由实际接触驱动。
- **频率**：控制 60 Hz；物理 240 Hz；记录数值轨迹 10 Hz；视频 30 fps
- **训练轮次**：不适用，没有 RL 训练轮次。
- **效果**：660×350×120 mm、3 kg 箱子，在 420 mm 桌面翻转并稳定释放。原记录 passed=true、continuous_table_contact_passed=true、released_stable_success=true；实际微小离桌间隙与接触容差均保留。
- **范围**：固定场景、假设摩擦参数下的接触仿真；不证明硬件、任意初态或 RL 泛化。

原桌面文件后来名为 `IK扶箱.mp4`。本次核验 SHA-256 与原记录的 `AR5_B06_双臂贴桌翻箱_完整仿真.mp4` 完全一致，且完整解码 1342 帧。原视频未重新生成或加速。
