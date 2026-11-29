# 第三组：从抬升卡顿到完整流程突破

这份档案重点保留**发现问题—试错—组合修复—原门槛验证—持续训练**的过程。最终成功率不替代过程中可复用的经验。

## 1. 卡点：孤立技能能工作，真实前序却接不上

原冻结2800轮策略在完整开发任务中0/256；真实Insert终点的关节状态与独立Lift初态不同。参数检修单记录左J5约−2.98与+2.91 rad、目标跳变约5.66 rad，有限位关节不能通过简单绕2π消除。原完整链中Lift底托/长指支持与连续达标不足，不能只看孤立Lift成绩。

证据：[原始验证全集](../../evidence/local_recovery/reports/native-final-verification-v1/verification.json)、[状态比较](../../evidence/local_recovery/reports/real-vs-bank-pose-comparison.json)、[全部组内尝试](../adjustment_rounds/)。

## 2. 仿真与修复思路

先从真实前序状态搜索连续机器人动作，保持不在阶段之间重置、不写箱体位姿、不降低物理门槛。随后使用成功完整轨迹做BC，并验证Hold起点；保留Push/Insert，只训练Lift/Hold。motor identity在原165维观测/26维绝对目标网络中传递上一关节目标，减少重启时不连续。

代码与记录完整保存，包括没有形成最终修复的负分支、接触停留、增量控制及真实衔接尝试。[原研究协议](../../evidence/local_recovery/reports/research-protocol.json)给出不可更改条件和开发/验证角色。

## 3. 参数调整的前后值与实际生效值

| 项目 | 调整前 | 调整后 |
|---|---|---|
| Lift actor学习率 | 5e−5 | 3e−6 |
| Hold actor学习率 | 1e−5 | 3e−6 |
| epochs / target KL | 5 / .025 | 3 / .02 |
| 阶段采样 | 见原runner | .10/.10/.50/.30 |
| Lift/Hold起点 | 独立阶段库 | 合格真实前序状态 |
| 策略与价值初始化 | 原训练状态 | 连续目标BC + MC critic校准 |
| Lift奖励与探索 | 原奖励/噪声 | 双侧底托与侧撑对齐；接触条件噪声 |
| 物理、成功门槛 | 原设置 | 保持 |

完整公式、BC/critic参数、噪声、KL保护及成功门槛见 [TXT检修单](第三版PPO抬升卡顿_参数级检修单.txt)、[参数JSON](第三版PPO抬升卡顿_参数对照与源码索引.json)、[CSV](parameter_changes.csv)。继承cfg中的 `eval_every=100` 不是恢复runner的实际50更新频率；四个actor LR写成3e−6不表示前两阶段也被更新。不能用配置表替代runner审查。

八份关键源码逐个与原检修单SHA核对一致：[source_check.json](source_check.json)。[代码](code/)、[修改前后diff](code_diffs/)与[部署初始化绑定](initialization_binding.json)可复查。BC/critic及奖励同时调整，缺少逐项消融，**只支持组合有效**。

## 4. 验证、训练与后续进步

| 阶段 | 记录 | 解释 |
|---|---:|---|
| 原策略同组开发 | 0/256 | 真实连续链，不是孤立技能 |
| 修复策略同组开发 | 218/256 | 同组对照 |
| 原协议独立初态 | 200/256 | 仍有共同来源/窄域依赖，非真机 |
| 服务器预检 | 209/256 | 扩大并行后实际检查 |
| 恢复第50更新，累计3373 | 245/256 | 后续开发，不是重新独立确认 |
| 最后恢复2677，累计6000 | 253/256 | 本次重新读取的历史最终开发评测 |

原始结果见[完整验证](../../evidence/local_recovery/reports/native-final-verification-v1/verification.json)、[部署预检](../../evidence/local_recovery/reports/native-server-preflight-and-running-diagnostics.json)、[最后评测](../../evidence/server/group03_recovery/outputs/ultra-native-pd-lift-recovery-v1/chain-2677.json)。原始评测周期及中途退步均在[总评测索引](../../evaluation_index.csv)和[曲线](../../figures/four_groups_history.png)中保留，不仅展示最好成绩。

原运行停在3323；恢复运行采用本地校验过的第10更新初始化，服务器记录更新11–2677。原launch声明累计计数基点3323；该计数不是从零开始、同一配置不间断训练的声明。本地model-10的SHA与部署 `validated_policy_sha256` 一致。本地恢复探索保留了额外分支，不能把这些更新再加到6000中。

## 5. 视频与适用边界

[5成功3失败合集](../videos/第三版_6号卡Ultra_第5073轮_5成功3失败_案例合集.mp4)与[来源收据](../videos/第三版_6号卡Ultra_第5073轮_5成功3失败_案例合集.json)保留第5073轮检查点的本地64起点评估：61/64。选出的五次成功与三次Insert失败是案例选择，不是8次随机独立评测。短版也保留在[视频目录](../videos/)。录像回放已捕获仿真物理，不是新评分试验。

原训练初态很窄：箱体XYZ总跨度约17.1/25.5/4.0 mm、Yaw约2.23°，Roll/Pitch近零；不代表第四组大范围泛化。调参过程中保留原控制频率、质量、摩擦、碰撞及成功条件。没有真机验证。可移植的是诊断步骤与参数作用关系，不能直接承诺同样数值在另一机器人或动作语义下有效。
