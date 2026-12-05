# AR5/B06 代表性仿真视频与实验介绍

归档日期：2026-12-05。视频使用原始已录制文件，运动、时间轴和失败片段均保留。发布日期不是重新评估日期。

[下载全部视频](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/tag/simulation-videos-20261205) · [输入输出、策略、控制频率和效果](EXPERIMENT_DETAILS.md) · [机器可读索引](manifest.json)

| 实验 | 权重/范围说明 | 时长 | 视频与证据 |
|---|---|---:|---|
| [早期 SideMove / v2 力矩策略复测](EXPERIMENT_DETAILS.md#sidemove-v2-torque-retest) | GPU6 第一轮后迁回 GPU5 的后续修复尝试；两例均未完成全链。不是 v1/GPU5 初次实验。 | 17.04 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v2-torque-retest.mp4) · [记录](evidence/sidemove-v2-torque-retest.json) |
| [SideMove v3 Ultra / 5073 轮](EXPERIMENT_DETAILS.md#sidemove-v3-ultra-u5073) | 一个成功和一个失败案例，原物理轨迹回放。 | 15.30 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073.mp4) · [记录](evidence/sidemove-v3-ultra-u5073.json) |
| [SideMove v3 Ultra / 5 成功 3 失败合集](EXPERIMENT_DETAILS.md#sidemove-v3-ultra-u5073-eight-cases) | 八例为显式选取案例；视频中成功比例不是总体成功率。 | 67.43 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v3-ultra-u5073-eight-cases.mp4) · [记录](evidence/sidemove-v3-ultra-u5073-eight-cases.json) |
| [SideMove v4 扩大起点范围 / 1400 轮](EXPERIMENT_DETAILS.md#sidemove-v4-expanded-u1400) | 等级 5/6 的精选成功和失败案例；2 倍速，未整合全手特训。 | 84.65 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u1400.mp4) · [记录](evidence/sidemove-v4-expanded-u1400.json) |
| [SideMove v4 扩大起点范围 / 6550 轮](EXPERIMENT_DETAILS.md#sidemove-v4-expanded-u6550) | 2 倍速；历史 6550 轮录像，不是已发布 8300 轮权重的新回放。 | 77.40 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-v4-expanded-u6550.mp4) · [记录](evidence/sidemove-v4-expanded-u6550.json) |
| [手部特训 / 四指慢速抬升保持 / 1500 轮](EXPERIMENT_DETAILS.md#hand-fourfinger-u1500) | 从已抓稳种子开始；仅 Lift/Hold，不覆盖推箱和插入；原速。 | 15.04 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-fourfinger-u1500.mp4) · [记录](evidence/hand-fourfinger-u1500.json) |
| [手部特训 / 全手及拇指侧面支撑 / 1050 轮](EXPERIMENT_DETAILS.md#hand-wholehand-u1050) | 从已抓稳种子开始；仅 Lift/Hold，不能当作完整搬箱成功；原速。 | 15.04 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/hand-wholehand-u1050.mp4) · [记录](evidence/hand-wholehand-u1050.json) |
| [RL 整合手部搬箱 / 1500 轮诊断](EXPERIMENT_DETAILS.md#sidemove-wholehand-merged-u1500) | 推接和插入完成，抬升超时；保留失败，不宣称全链成功。 | 22.28 s | [MP4](https://github.com/Levi-0805/DexLab-AR5-SideMove/releases/download/simulation-videos-20261205/sidemove-wholehand-merged-u1500.mp4) · [记录](evidence/sidemove-wholehand-merged-u1500.json) |

## 如何下载与核验

使用有权访问该私有仓库的 GitHub 账号：

```bash
gh release download simulation-videos-20261205 --repo Levi-0805/DexLab-AR5-SideMove --dir simulation-videos
cd simulation-videos
sha256sum -c SHA256SUMS
```

MP4 保存在 Release 附件，索引、截图、输入输出说明、原始收据和验证结果随本分支进入 Git。原始视频未重编码，校验值可用于确认下载完整性。
