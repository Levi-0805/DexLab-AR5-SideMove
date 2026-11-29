from pathlib import Path
import sys,json,torch,numpy as np
r=Path(__file__).resolve().parents[1];out=r/'robust-v1';sys.path.insert(0,str(r/'report-tools'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
f=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');p=torch.load(out/'proposals.pt',weights_only=False);q=torch.load(out/'qualified-development-starts.pt',weights_only=False);accepted=torch.zeros(len(p['states']),dtype=torch.bool);accepted[q['proposal_indices']]=True
fig,axes=plt.subplots(1,3,figsize=(11,3.3))
for ax,k in zip(axes,[1,2,3]):
 mask=p['level']==k;xy=p['offset'][:,:2].numpy()*100;ax.scatter(xy[mask&~accepted,0],xy[mask&~accepted,1],c='#ba6262',marker='x',label='未通过');ax.scatter(xy[mask&accepted,0],xy[mask&accepted,1],c='#147d86',label='初始物理通过');ax.set_title(f'第{k}档：{int((mask&accepted).sum())}/96',fontproperties=f);ax.set_xlabel('X 偏移 (cm)',fontproperties=f);ax.set_ylabel('Y 偏移 (cm)',fontproperties=f);ax.grid(alpha=.2)
axes[0].legend(prop=f,fontsize=8);fig.tight_layout();fig.savefig(out/'coverage.png',dpi=170)
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
pdfmetrics.registerFont(TTFont('CN','/usr/share/fonts/truetype/arphic/uming.ttc'));dest=Path('/home/aaa/桌面/SideMove_RobustPose_v1_鲁棒模型设计与初步验证.pdf');c=canvas.Canvas(str(dest),pagesize=(595,842));y=795

def line(s,size=11):
 global y
 c.setFont('CN',size)
 lines=[];current=''
 for char in s:
  if pdfmetrics.stringWidth(current+char,'CN',size)>505:
   lines.append(current);current=char
  else:current+=char
 if current:lines.append(current)
 for text in lines:
  assert y>35, ('Page overflow',text)
  c.drawString(45,y,text);y-=size+7

def gap():
 global y;y-=8
line('SideMove RobustPose v1：鲁棒模型设计',19);line('GPU5 Torque｜本地设计原型与初始状态验证｜2026-11-28',10);gap()
line('定位：视觉定位 → 可达预抓取位 → 四阶段 PPO → 接触闭环保持。',12)
line('当前交付是可执行的状态生成、物理验证工具及训练设计，尚无训练完成的鲁棒权重，也未替换服务器任务。');gap()
line('1. 模型与任务接口',14)
line('沿用四个独立 MLP、193 维观测、26 维绝对关节目标；策略 50 Hz，显式 PD 1000 Hz。按箱体姿态计算双手预抓取目标，以原关节分支求 IK，并检查残差和关节余量。')
line('扩大初始域后 Push 也需要适配，计划训练全部四阶段。后续阶段的初始库由真实成功前序状态采集，不能仅把旧阶段目标平移后视为有效。');gap()
line('2. 随机化课程',14)
line('第一档：箱体 X/Y 各 ±2 cm，Yaw ±5°，桌面高度 ±5 mm。')
line('第二档：箱体 X/Y 各 ±5 cm，Yaw ±10°，桌面高度 ±1 cm。')
line('第三档目标：箱体 X/Y 各 ±10 cm，Yaw ±20°，桌面高度 ±2 cm。')
line('桌面 X/Y 固定；箱体 Z 由桌面和箱高决定，Roll/Pitch 保持平放。额外加入预抓取定位误差：各轴 ±2 mm、Yaw ±1°。本版误差仅影响手部预抓取，尚未实现在线观测噪声或时延。');gap()
line('3. 学习与升级条件（设计值，尚未启用）',14)
line('采样计划：40% 旧域、40% 当前档、20% 边界与定位误差；在空间分区内平衡采样。每档连续三次开发评估完整任务 ≥80%、最差有效分区 ≥70%、旧域退步不超过 5 个百分点才升级。')
line('PPO 起始配置：4096 并行环境、minibatch 8192、horizon 64、3 epochs、actor LR 3e-6、target KL 0.02。先具备可靠闭环初始化，再用完整回合回报初始化 critic。当前 BC 与 DAgger 尚未达到此条件。')
line('保持原抬升连续 25 步和保持 150 步判定。最终每档冻结 256 个独立起点，测试确定性、随机动作、重排重复和定位误差；独立测试不能参与调参。')
c.showPage();y=795
line('初步验证：范围变大后，抓取可行性成为限制',17);gap()
line('每档 96 个开发提案，含 8 个 X/Y/Yaw 组合边界点；所有拒绝样本均留档。只检查起始状态，不代表完整搬运成功率。')
for k,label in [(0,'标称位'),(1,'第一档'),(2,'第二档'),(3,'第三档'),(4,'第一档 + 定位误差')]:
 a=json.loads((out/'qualified-development-starts.json').read_text())['levels'][str(k)];line(f'{label}：提出 {a["proposed"]}，IK/几何通过 {a["ik_valid"]}，初始物理通过 {a["physically_valid"]}。')
gap();c.drawImage(str(out/'coverage.png'),40,y-172,width=515,height=155);y-=192
line('主要限制与下一步',14)
line('现有抓取族在扩大范围后受到关节限位、接触和支撑限制。IK 求解失败不等于机械臂在所有姿态下不可达；下一步应在同一腕部安全分支内搜索不同掌姿、靠近方向和手指配置，扩大有效预抓取区域。')
line('第一档已有 53 个物理有效开发起点，但覆盖不完整。不能把这些筛选后的起点包装成覆盖整个 ±2 cm / ±5° 范围的模型。需逐分区记录提出率、可达率、初始物理有效率和完整任务成功率。')
line('当前本地改进策略曾在批量测试完成 13/64，DAgger 版本为 7/64；录像复测的两个起点均卡在插入。先解决闭环执行稳定性，再开展扩大域的完整 PPO 训练。');gap()
line('复现文件',14)
line('工作目录：workspace/sidemove-lift-recovery-20261127/robust-v1')
line('model-design.json：模型与课程设计；proposals.pt：全部提案及 IK 拒绝记录；qualified-development-starts.pt：有效初始状态；对应 JSON：分档覆盖与物理检查结果。')
line('脚本：build_robust_pose_proposals.py、qualify_robust_pose_proposals.py。物理资格检查使用原 Torque 的支撑、速度和碰撞阈值；未使用策略成功率过滤初始库。',10)
c.save();print(dest)
