# SidePivotReference：AR5 侧推—自然开口—双手托底

2026-11-09，所属会话 `oc_4de57e7f88ad903e1a3406bcb3d0914b`。用户要求停止其 OpenArm SideMove 双机训练和小时巡检，改用本仓库机器人生成规则参考。本项没有启动新训练；现有 SmallBoxHolding 服务与代码保持原样。

## 已得到什么

AR5 固定底座、ZWHAND-B06，沿平台向右推箱子，右手接住下垂侧，利用重力形成左侧缝隙，左手插底，双手调平、移至中间并抬起保持。只控制机器人关节目标和重力补偿。箱子在初始化之后不允许写入位姿、速度或外力；没有焊接、隐藏支撑、策略或动作教师。

选中原始 8 配方批次的 env0：前 22.08 s 原样截取，1104 个 50 Hz 状态。22.08 s 后不拼接、不修正运动。原批次是不同规则参数的筛选，不能将通过数量解释为 DR 成功率。视频先正常播放，再附开口与插入的四倍慢放；画面是原生物理记录的双视角回放，渲染本身不声称生成新动力学。

| 项目 | 实测或配置 |
| --- | --- |
| 箱体 XYZ 尺寸 / 质量 | 34.5 × 64 × 12.5 cm / 1 kg |
| 平台 XYZ 尺寸 / 台面高度 | 65 × 64 × 20 cm / 55 cm |
| 初始箱心 / 平台中心，m | `[.30,.20,.6125]` / `[.4525,.20,.45]` |
| 坐标 | +X 向前、+Y 向机器人左、+Z 向上；平台右边缘 Y = −.12 m |
| 规则 / 物理频率 | 50 / 300 Hz，无 DR |
| 右侧倾转时的左侧最大开缝 | 42.71 mm |
| 全程最大箱体倾角 | 7.67° |
| 最后 3 s，右 / 左四指底部平均承力 | 4.366 / 4.498 N |
| 最后 3 s，右 / 左最小承力 | 4.213 / 4.337 N |
| 最后 3 s，每手承力四指数 | 4 / 4；每指阈值 0.05 N |
| 最后 3 s，整箱最低点离台最小值 | 104.13 mm |
| 最后 3 s，平台最大承力 | 0 N |
| 首次连续保持 3 s | 21.58 s；所选末帧为 3.5 s 连续保持 |
| 全程非手部碰箱 / 臂碰平台力 | 0 / 0 N |
| 最后 3 s，右 / 左掌面侧壁法向力 | **0 / 0 N** |

**抓姿的限制：四指真实托底和搬起已验证，掌面贴壁承力尚未形成。** `physical_rule_hold_success=true`、`natural_opening_route_qualified=true`，但 `full_requested_grip_qualified=false`。末段底部承力中心 X 接近底边中点（约 −3 至 −4 mm）。承力来自真实接触点及法向力，按箱体当前坐标判断底面；不是仅靠手指接近底部推断受力。

## 阶段与实现

| 原始时间 | 规则阶段与物理事件 |
| --- | --- |
| 0–3.96 s | 从无穿模 ready 位姿接近；左手建立推动接触，右手在平台外准备 |
| 3.96–8.88 s | 左推，右手随箱；8.88 s 箱心越过右边缘约 21.8 mm |
| 8.88–9.90 s | 右手下让；重力自然倾转，左侧开缝约 42.7 mm |
| 9.90–12.54 s | 左手小退、弯指下降并插入箱体底边中部，双手建立承托 |
| 12.54–15.56 s | 右手抬升，箱体调平离台 |
| 15.56–18.58 s | 双手将箱体移回中间、抬至约 72 cm 箱心高度 |
| 18.58–22.08 s | 连续双手托底、离台和稳定保持 |

规则使用当前箱体位姿与真接触反馈、IK 和限速目标；这些是参考控制器的仿真状态，不是新增到现有 RL actor 的观测。阶段转换会检查越边、开缝、底部负载等条件。没有为跨阶段重置机器人或箱体。

AR5 每侧 7 臂关节、6 手主动关节；20 个从动关节保留原生 mimic。PD/力矩沿用资产配置与模型重力补偿。B06 的 1 Nm 上限是未标定仿真占位参数。

设置的臂驱动速度上限为 1.5 rad/s，手为 2.5 rad/s；**实际接触瞬态不是严格速度夹紧**。原生选中 case 全时域子步最大臂速度约 1.95 rad/s（配置值的 1.302 倍），所选 50 Hz 记录最大约 1.72 rad/s。最大臂力矩达到设置上限。本参考不能作为硬件动力学或真机安全认证。

## 可达性与碰撞核查

- 原生实际关节经独立 FK 到左右掌部的位置差均不超过 1.9 μm；最大 IK 目标位置残差右手约 44.7 μm、左手约 0.36 μm。
- 原生自碰撞开关保留资产原来的关闭状态，因此另用原始 URDF 碰撞网格做离散 FCL 核查：534 帧、2517 次候选相交检查；倾转、插入、调平每 20 ms 检查，其余每 100 ms。
- 未检出非手部碰箱、机器人与平台非手部相交、非邻近自碰撞。左手指与平台有接触，最大网格穿入约 **1.34 mm**；不宣称全部接触为零或连续无碰撞。固定组件合并，图距离不超过两个活动关节的邻接几何对不纳入自碰撞检查。
- 使用前移和抬高的平台场景，AR5 本身可完成此样例，不需要给底座增加左右移动自由度。它不是对全部平台位置或随机场景的可解性证明。

## 文件与复现

本机数据根目录：

```text
/home/jiamandu/dexlab-ar5-experiments/side-pivot-reference-20261109-v1/
  pilot03/trace.json                       原始 8 环境完整轨迹
  pilot03/executed_script.py               实际执行的控制器快照
  pilot03/report.json                      阶段、约束与保持记录
  baseline03-selected/selected_trace.json  所选 env0 的原样成功前缀
  baseline03-selected/selected_trace.csv   标量时序表
  baseline03-selected/report.json          前缀记录及原始 case 的峰值审计
  baseline03-selected/parameters.json      所选配方
  render-selected03-env0/side_pivot_reference.mp4
```

运行前在 Isaac Sim 5.1 / Isaac Lab 环境中获取 Git LFS 资产，选没有其他任务且资源足够的 GPU。下列命令仅生成规则轨迹；不会启动训练或电机。

```bash
git lfs pull
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# 保留本次实际批次配置，以原始 env0 选择参考；输出目录必须不存在。
python scripts/side_pivot_reference.py \
  --parameters configs/SidePivotReference.json --output /tmp/ar5-rule-run --steps 1800
python scripts/select_side_pivot_reference.py \
  /tmp/ar5-rule-run/trace.json /tmp/ar5-rule-run/report.json \
  --env 0 --output /tmp/ar5-rule-selected
python scripts/render_side_pivot_trace.py \
  /tmp/ar5-rule-selected/selected_trace.json /tmp/ar5-rule-selected/report.json \
  --output /tmp/ar5-rule-video
```

接触求解与 GPU 批次可能影响重现；此命令重跑物理，不是逐帧强制跟踪。单个 `parameters.json` 可独立运行，但不能把改变批次后的轨迹视为逐位相同。回放已保存记录可得到本次视频对应运动。

`configs/SidePivotKinematics.json` 是从交付 URDF 提取的变换、轴、限位，已与原生 USD 的 FK 核对。正常运行不需要 URDF；重新提取或 FCL 检查需要原交付 URDF 及碰撞网格，分别使用 `scripts/build_side_pivot_kinematics.py`、`scripts/audit_side_pivot_collisions.py`。IK 实现源自 DexLab-OpenArm MIT 代码。

原始资产 SHA256：`6db4efd6c08c0dfb8f21784f91a0b8f5d8ee54886990d415de4a670cce5e891e`。
原始批次 trace SHA256：`36a9023d418dcd3f72a385563803c5130947d81496f46dbd3bed70b3563804c2`。
所选 trace SHA256：`55dddbbc8f3eee5badeaef2620a2501c6fa43eaebd7f58feee8f8464b9dc4d0b`。
视频 SHA256：`95cdc4d50d917053871b9976fcb76972c231b957936f5cf2b0be483688a220a2`。

数值报告与指标图见 [reference/side-pivot-20261109](reference/side-pivot-20261109)。CPU 原有测试 8/8 通过，新规则模块通过语法检查；原生物理和离散 FCL 证据独立保存。没有把失败的其他配方或掌面微调试验替换成成功记录。
