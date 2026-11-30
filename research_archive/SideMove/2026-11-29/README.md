# SideMove 四组逐轮科研存档 · 2026-11-29

本次把已经发生的训练、调参、失败、验证和录像整理为可检查的历史快照；不开展新训练，不改变线上任务。服务器只读采集起始时间为 **2026-11-29 22:25:51 +08:00**。工作树与分支独立，项目为 **Levi-0805/DexLab-AR5-SideMove**。

## 从这里进入

| 用户定义组别 | 目录 | 本次可取得的主训练日志 | 最后保存的全链开发评测 | 本次归档记录数* |
|---|---|---|---|---:|
| 第一组：GPU5 初次实验 | [第一组](group01-GPU5-initial/README.md) | 1–666 | 第600轮：0/256 | 666 |
| 第二组：GPU6 第一轮，后来迁回GPU5 | [第二组](group02-GPU6-first-round/README.md) | 恢复的1–1032，加1033–2850 | 第2800轮：0/64 | 2882 |
| 第三组：GPU6 Ultra | [第三组突破经历](group03-GPU6-Ultra/breakthrough/README.md) | 原始1–3323；服务器恢复11–2677；本地初始化及其他尝试另存 | 累计6000：253/256 | 6346 |
| 第四组：扩展工作空间 | [第四组](group04-expanded-workspace/README.md) | 1–1900，另有独立集成smoke | 第1850轮：114/128 | 1901 |

\* 记录数包括本地分支尝试和独立smoke，**不是累计主训练轮数，不是独立试验样本数**。第二组曾在GPU6运行，后来接续到GPU5；历史文件的“version2”等运行别名原样保留，不能据显卡位置重新编号。

![四组已保存的开发评测](figures/four_groups_history.png)

图只连接已保存的评测点，连接线不表示中间轮次均被评测。第三组虚线为3323的恢复计数基点。第四组跨课程、采样和奖励调整，曲线不能解释为固定分布下的学习提升。

## 每组、每次调整、每轮怎样找

- `group*/adjustment_rounds/<原尝试或接续名>/`：一项调整一个文件夹，保留原因可取得的原协议、声明参数与冻结参考比较、脚本及结果索引；失败、回退和无效尝试均保留。
- `group*/runs/<run_id>/updates/update-000001/record.json`：一条已保存更新一个文件夹。记录包含原始损失、学习率、KL、采样、成功统计等原字段，并链接共享配置/代码上下文。重复更新号增加 occurrence 后缀，不互相覆盖。
- `group*/evaluations/<run_id>/update-.../<chain|eval|eval-noisy>/`：完整评测与孤立/带噪评测分别保存，不能混用分母。
- `group*/videos/`：原视频与对应JSON收据；第三组保留5成功3失败合集和短版，第四组保留扩域演示，第二组保留未成功的复测。**没有历史逐轮录像的轮次明确缺失**，不会把新回放伪装成当时录像。
- [逐更新索引](update_index.csv)、[评测索引](evaluation_index.csv)、[机器摘要](summary.json)：可检索全量记录。
- `evidence/server/`、`evidence/local_recovery/`：原始协议、日志、结果、脚本、来源和失败证据；jsonl/log仅做无损gzip。
- `source_snapshots/`、[Git来源](provenance/git_sources.json)：三份已提交代码快照与完整SHA；服务器源码及本地恢复源码另有逐文件哈希。

## 重点：第三组为什么应当完整保存

第三组不是单纯“训练更久”。保存了真实前序状态与独立阶段起点不一致、连续动作初始化、成功轨迹BC、价值网络校准、支撑奖励、阶段比例、PPO更新强度及实际runner覆盖之间的关系。详见[突破经历](group03-GPU6-Ultra/breakthrough/README.md)、[参数前后表](group03-GPU6-Ultra/breakthrough/parameter_changes.csv)与[完整参数检修单](group03-GPU6-Ultra/breakthrough/第三版PPO抬升卡顿_参数级检修单.txt)。

组合方案同组开发0/256→218/256；原始独立初态验证、后续开发曲线、全部失败轨迹收据分别保留。没有逐项消融，不能声称其中某一个参数单独造成突破。训练继承、示范数据及窄初态范围均是解释结果不可省略的条件。

## 核验与边界

仓库根目录执行：

```bash
python scripts/archive_sidemove_research.py --output research_archive/SideMove/2026-11-29 --verify
```

它逐文件核对SHA-256，将每个更新JSON与归档原日志逐行独立对照，并完整解码4个视频。结果见 [verification.json](verification.json)。这验证存档一致性，不是新训练或新独立任务评估。FFmpeg不在PATH时使用 `--ffmpeg /path/to/existing/ffmpeg`；本机采用已有Isaac环境中imageio附带的FFmpeg 7.0.2，没有改动全局环境。

本次是**代码、参数、结果、日志及视频存档**，不是每轮全部权重、初态银行及物理张量的完整镜像。检查点元数据和可取得的历史哈希保留；未搬运的权重在[服务器清单](provenance/server_readonly_snapshot.json)和[本地缺项表](provenance/exclusions.json)明确标记。第三组本地第10次恢复更新权重已另外哈希核对，确与实际部署策略相同。

各组 `primary_lineage.csv` 把主运行计数与确切原记录一一对应，第三组含本地初始化1–10与部署哈希绑定。主运行标签合计11,416轮，另有379条组内/集成探索更新。它们不是独立样本数。

采集时源文件读前/读后变化为0；多个进程间仍不是原子快照。后续轮次另建日期或序号目录追加；本目录冻结后不追写，不倒推缺失参数，不覆盖旧失败。研究脚本/数据可能需要原项目的仿真及资产许可；本次没有重新授权第三方内容。
