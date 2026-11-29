# 四组训练的科研积累存档规则

已有存档：[2026-11-29四组全索引](../../research_archive/SideMove/2026-11-29/README.md)。用户要求每组、每轮都保留调整与进步，尤其是第三组通过调参突破Lift卡点的过程。

## 编号与内容

组号固定：第一组GPU5初次；第二组GPU6第一轮（后来可迁移显卡）；第三组GPU6 Ultra；第四组扩展工作空间。物理显卡、实验别名、组内v1/v2尝试、PPO更新号与累计计数分别记录。

每次参数/代码/仿真设计调整建立独立文件夹，记录问题、假设、父检查点、声明配置、runner实际覆盖、源码SHA、未改变的门槛、验证、失败、回退与视频来源。单纯多一轮PPO更新也保留原metrics行和上下文引用；共享代码不必每轮重复复制。

所有已保存轮次归档；没有保存的资料写缺项。不得用新录像冒充历史录像，不得把开发复测算独立确认，不得只保留最佳轮次。第三组的组合修复包含多项同时变化，没有消融时不把突破归因于某一个LR。

## 追加与复核

历史日期目录封存；下一次在新的日期或快照序号下追加。先以只读方式取得指定SideMove目录的有限文本/源码快照，不读取无授权仓库，不收集认证信息、环境缓存或无关文件。保持训练运行。

```bash
# 在获授权的服务器/同目录机器上，只读采集，输出位置位于训练目录之外：
python scripts/collect_sidemove_archive_snapshot.py \
  --root group03_recovery=/absolute/authorized/training/root \
  --output /separate/archive/new-snapshot.zip

# 取回并解压已核对传输哈希的只读快照，保留snapshot_manifest.json。
python scripts/archive_sidemove_research.py \
  --output research_archive/SideMove/NEW-SNAPSHOT \
  --server-snapshot /path/to/extracted-snapshot \
  --local-recovery /path/to/recovery-research

# 在封存前补充本次可取得的附件和解释；2026-11-29特定的四组附件：
python scripts/build_sidemove_archive_summary.py \
  --archive research_archive/SideMove/NEW-SNAPSHOT \
  --desktop /path/to/attachments --recovery /path/to/recovery-research

python scripts/archive_sidemove_research.py --output research_archive/SideMove/NEW-SNAPSHOT --seal
python scripts/archive_sidemove_research.py --output research_archive/SideMove/NEW-SNAPSHOT --verify
```

`--seal`是归档编排工具在审核完毕后创建清单的显式动作，不能对已发布快照用它掩盖变更。`--verify`检查完整性、逐行回放及视频完整解码，不访问服务器，不需要训练环境。常规核验仅需要Python标准库和FFmpeg；可用 `--ffmpeg /path/to/existing/binary` 指定已有二进制，重画曲线另需matplotlib。

本次只搬运代码/参数/结果/日志/视频；权重与大型物理张量有缺项清单。需要完整可重训/可推理分发时，另按原资产和权重许可、容量与Git LFS约定归档，不把文件路径当成已经上传的文件。

最终提交并推送独立分支，核对远端SHA；不自动合并。当前记录不意味着已经启动定时存档服务。
