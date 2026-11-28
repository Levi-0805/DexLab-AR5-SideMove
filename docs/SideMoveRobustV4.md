# SideMove Native 第四版：固定桌面上的初始位姿适应

第四版继承第三版 Native Ultra 的四个策略，扩大箱子相对固定桌面的初始 XY 和 Yaw 范围，并重新训练四个阶段。分支为 `robust-native-v4-20261128`，远端仅使用 `Levi-0805/DexLab-AR5-SideMove`。

父权重固定为第三版累计 5073 轮（修复训练本地 1750 轮），SHA256 为 `5698f70d8d32236a355b4e2f7492f12a2d2a4e65f7e6e9f9023fff12a5138d88`。第四版轮数从零开始；父权重文件没有 Adam 状态，第四版重新建立优化器。后续断点则保存并恢复 Adam、采样器、课程回放、样本累计数和随机数状态；仿真中的未结束回合在恢复时重新开始。

## 控制与任务

使用 Native lab 模型、PhysX implicit PD 200 Hz、策略 50 Hz、165 维观测、26 维绝对关节目标。机械臂十四个连杆采用原来的理想重力补偿，手和法兰继续承受重力。手部辨识未纳入本次工作。四步成功判据、接触物理、动作限位和抬升修复奖励保持原方案；原评估器仅增加可选的实际接近初始化入口，默认评估行为不变。

桌子不随箱子平移。箱子 Z 由桌面高度和箱体尺寸决定，Roll/Pitch 为零，仅独立改变 XY/Yaw。因此，这一版本不是任意六自由度物体位姿策略。

| 等级 | X/Y 各自半范围 | Yaw 半范围 |
|---|---:|---:|
| 0：标称对照 | 0 | 0 |
| 1 | ±2 cm | ±5° |
| 2 | ±5 cm | ±10° |
| 3 | ±10 cm | ±20° |

较大范围是待验证目标。原 Push/Insert 的绝对 Yaw 成功门槛约 10.3°；20° 初始偏角要求策略真正转正箱子。

## 可执行的起点和接近

左手预抓取随箱子变化，接收手先相对固定桌沿等待。IK 使用 Native 供应商关节限位并保留 0.025 rad 的总求解余量，避免沿用显式力矩基线的另一套限位。候选接触位允许沿箱子长边调整，并保留腕关节分支连续性。

接近从同一个固定待机手位开始，在箱体外完成姿态对齐，通过短笛卡尔路径段驱动真实 Native PD。接近后继续执行 PPO 时不重置机器人或箱子。箱子仅在一个候选回合开始时初始化；接近及四阶段评估都禁止写箱体状态或施加外力。

起点验收同时检查 IK、接近过程、原物理初始门槛、静置和训练 reset 回放。接近期间箱子移动必须小于 5 mm；静置后的实际 XY/Z 和 Yaw 也要保持所请求的起点，Yaw 偏差小于 2°。所有拒绝都写入 `coverage.json` 的 ledger，最终范围成绩将拒绝项计入失败。不能仅用通过者的成功率代表整个矩形范围。

## 训练与课程

训练 reset 保留 40% 原范围样本，其余使用当前范围，按 XY/Yaw 正负的八个空间分区采样。四个 Actor/Critic 都进行 PPO 更新；Lift/Hold 保留父模型的 motor identity 通道。

原范围继续使用原来 40% 的 Push 中间状态课程。新范围只采集实际成功 Push 回合中的 left-contact / approach-edge / receiver-support 三类中间状态，并保存真实历史量。某个分区三类各有至少八条记录后，也以 40% 比例使用它们；此前从完整新范围起点开始。后续 Insert/Lift/Hold 回放只能来自真实成功的前驱终点。开发或测试评估禁止向这些库写入数据。

从等级 1 开始。连续三次开发评估同时满足以下工程门槛才扩大范围：

- 当前和下一档的起点覆盖率均至少 95%。
- 从待机接近到保持完成的总成功率至少 80%，最差分区至少 70%。
- 原范围相对固定父权重下降不超过 5 个百分点。

原范围下降超过 5 个百分点时，恢复最近通过回归门槛的权重与优化器，并降低 Actor 学习率。数据覆盖不合格时保持当前档，保留未解决区域。这里的门槛用于训练决策，不是统计置信保证。

## 评估与简报

训练、开发、保留测试分别使用不同随机种子和银行源索引。开发使用原 holdout 前 256 行，保留测试使用后 256 行；原范围回归评估也遵守这个划分。只有训练集固定加入八个边界角点，开发/测试单独随机抽样。历史银行是生成状态，不能把分开的索引称作独立实机轨迹。

每 100 轮做完整连续开发评估及原范围回归，每 500 轮保存 JSON、中文简报和被评估权重。简报同时报告总成功率、每阶段到达数/成功数、最差分区、起点覆盖和回退情况。训练奖励、从某一阶段直接开始的成绩不能替代完整流程成功率。

`evaluated-N.pt` 对应该轮评估；若发生回退，`model-N.pt` 为回退后的后续训练权重。保留集只在阶段训练结束后运行，不用于调参或升档。定位误差、时延、执行扰动和真实硬件仍需要另行验证。

```bash
python scripts/side_move/robust_v4/build_domains.py \
  --parent artifacts/robust_v4/parent-5073.pt \
  --output artifacts/robust_v4/train-v2 --split train \
  --count 256 --num-envs 128 --seed 2026112801 --validate-approach --headless

python scripts/side_move/robust_v4/train.py \
  --parent artifacts/robust_v4/parent-5073.pt \
  --train-domains artifacts/robust_v4/train-v2 \
  --development-domains artifacts/robust_v4/development \
  --output outputs/robust-native-v4 --num-envs 512 --minibatch 4096 \
  --updates 1500 --eval-every 100 --headless

python scripts/side_move/robust_v4/evaluate.py \
  --checkpoint outputs/robust-native-v4/latest.pt \
  --domains artifacts/robust_v4/test --output outputs/robust-native-v4/final-test \
  --num-envs 256 --final-test --headless
```

运行前需要原 Native 工程依赖及本地 `.migration-cache/dexgym-lab` 资产；资产指纹必须与物理验收银行一致。运行环境不改变原模型资产。服务器独立目录为 `/home/shizhanxu/sidemove-robust-v4-20261128`，6 号卡启动较小并行批次，原第二、第三版不被本脚本终止。

本次第四版首段设为 1500 轮，每 500 轮生成简报；是否继续扩大训练预算由该段结果决定。原第二、第三版已有的累计 6000 轮目标保持独立。

## 本次起点验收

| 范围 | 训练候选通过 | 开发候选通过 |
|---|---:|---:|
| 标称 | 256/256 | 128/128 |
| ±2 cm / ±5° | 256/256 | 128/128 |
| ±5 cm / ±10° | 250/256 | 126/128 |
| ±10 cm / ±20° | 155/256 | 86/128 |

以上是接近、静置及 reset 回放的通过数，尚未代表搬运策略成功率。最大范围的失败包括碰撞、箱子位移、规划不可达及部分数值发散，尚不具备开放该档课程的条件。完整候选账本见 `artifacts/robust_v4/*/coverage.json`，简要指纹见 `reports/SideMoveRobustV4/qualification-summary.json`。

第四版的原范围保留部分同时继承修复后第三版的训练协议：8192 个真实 Insert 终点作为 Lift 起点、1177 个额外通过原始 150 控制步保持验收的 Hold 起点，原范围阶段比例为 0.1/0.1/0.5/0.3。Lift 在双侧支撑和离桌已经成立时使用原来的接触噪声规则，最低因子 0.3；其余阶段不受该规则影响。输入及源文件指纹见 `reports/SideMoveRobustV4/parent-protocol.json`。新范围的后续起点仍由第四版实际前驱执行产生。
