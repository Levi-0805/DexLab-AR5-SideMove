from pathlib import Path
import sys,json,hashlib
from xml.sax.saxutils import escape
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'report-tools'))
from reportlab.platypus import BaseDocTemplate,PageTemplate,Frame,Paragraph,Spacer,Table,TableStyle,FrameBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
pdfmetrics.registerFont(TTFont('CN','/usr/share/fonts/truetype/arphic/uming.ttc'))
OUT=Path('/home/aaa/桌面/第三版PPO抬升卡顿_参数级检修单.pdf');W,H=841.89,1190.55;CW=375
styles={k:ParagraphStyle(k,fontName='CN',fontSize=z,leading=l,wordWrap='CJK',spaceAfter=5,textColor=colors.HexColor('#173447')if k=='h'else colors.black)for k,z,l in [('b',9.4,13.3),('h',12,17),('s',8.2,11.2)]};story=[];plain=[]
def p(t,k='b'):
 t=t.replace('ᵢ','_i').replace('ₙ','_n')
 plain.append(t);story.append(Paragraph(escape(t).replace('\n','<br/>'),styles[k]))
def h(t):story.append(Spacer(1,5));p(t,'h')
def table(rows,widths):
 plain.extend(' | '.join(map(str,row))for row in rows);t=Table([[Paragraph(escape(str(x)),styles['s'])for x in row]for row in rows],colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4eff3')),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#aebfc9')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]));story.append(t)
p('适用现象：孤立 Lift 有进步，但 Push→Insert→Lift→Hold 全链路卡住；或箱体短暂离桌、接触随后丢失。按 ①→⑦ 执行，逐项留存检查记录。','s')
h('① 先定位卡点，不先降低成功门槛')
p('□ 每步记录：stage、阶段停留步数、连续达标步数、箱体最低点离桌高度、左右底托/侧撑、桌面承力、线速度/角速度、非手部碰撞力、target-上一 target。每次失败保存触发条件和持续失败时长。')
p('□ 检查左/右碰撞体、刚体名索引、接触力符号与传感器绑定。区分长指底托与掌/拇指侧撑；不能用总接触力冒充底托。阶段切换由物理条件触发，保留超时作为失败上限。')
p('□ 对比“真实 Insert 结束状态”和“独立 Lift 初态”。本例左 J5 约 -2.98 rad 对上 +2.91 rad，限位 ±3.1067 rad；原目标跳变约 5.66 rad。有限位关节不能直接绕 2π 修复。')
h('② 修复衔接与训练起点（关键代码修改）')
p('□ 先在真实前序状态上搜索只控制机器人的连续动作参考，确认能抬升并保持 3 s；禁止中途重置或写箱体位姿帮助成功。原例 CEM 参考完整开发测试 167/256。')
p('□ 用成功完整轨迹做行为克隆（BC），再训练 PPO；不能只把孤立成功的 Lift 网络接上去。Lift 重放实际 Insert 终点；Hold 起点额外通过原 150 步保持验证，至少 32 个有效状态。')
p('□ PPO reset 阶段概率固定为 [Push,Insert,Lift,Hold]=[0.10,0.10,0.50,0.30]；Lift/Hold 的阶段重置起点 100% 用合格前序库。保留 Push/Insert 参数，只更新 Lift/Hold。Push 内部 40% 初态课程仍保留，它不是上面的阶段概率。')
h('③ PPO 参数：以实际生效值为准')
table([['项目','修改前','修改后 / 说明'],['Lift actor 初始 LR','5e-5','3e-6（约降 16.7 倍）'],['Hold actor 初始 LR','1e-5','3e-6（约降 3.3 倍）'],['最低 actor LR：Lift / Hold','5e-6 / 5e-7','均 1e-8'],['epochs / target_kl','5 / 0.025','3 / 0.02'],['critic_lr','3e-4','3e-4，保持'],['γ / GAE λ / PPO clip','0.995 / 0.95 / 0.2','保持'],['服务器 num_envs / minibatch','4096 / 8192','保持；批次按阶段拆分'],['rollout horizon','64 步','保持；4096×64=262144 个环境步/轮，非 262144 个完整回合'],['定期完整评估','每 100 轮','每 50 次恢复更新；每次 256 初态'],['恢复脚本保存频率','不作本次原因归因','latest 每 5 次恢复更新；评估时另存 model']], [106,91,178])
p('注意：新 cfg 中四个 actor LR 均写成 3e-6，但 batch 只选择 stage≥2 更新；不能据此说 Push/Insert 也被训练。继承 cfg 的 eval_every=100 不代表生效频率，恢复 runner 使用命令行 --eval-every 50。','s')
h('④ 保留已有 KL 保护，不把它误算成新增机制')
p('PPO actor/critic 梯度范数均裁到 1.0；更新前 KL>0.02 停止该阶段 actor 更新；更新后 KL>0.04 回滚并减半尝试 LR，最多 6 次。阶段最大 KL>0.04 时 LR÷1.5；<0.01 时 LR×1.05，上限初始 LR、下限 1e-8。critic 可继续更新。')
p('熵系数没有手工统一设零：ent=0.001×max(0,1-E/500)，E=该阶段累计样本数/131072。Gaussian std 下限 0.25×initial_std；上限 [2-0.8×min(1,E/1500)]×initial_std。这些为继承机制。','s')
p('物理参数保持：隐式 PD 200 Hz / 策略 50 Hz；本次没有调大摩擦、改质量、加力矩上限或修改碰撞几何来取得成功。','s')
h('排查结论填写')
p('主卡点：________  目标跳变：________ rad\n左/右支撑不足：________  新方案完整成功：____/____\n代码提交/模型哈希：________________  日期：________')
story.append(FrameBreak())
h('⑤ 动作初始化、BC 与价值网络校准')
p('连续目标：原 165 维观测、26 维绝对关节目标不变。在原 ELU MLP 内保留 26 个正值通道，将 obs[52:78]（上一电机目标/π）精确传递到输出；正偏置 11；输出换算 π/action_scale。训练时保护该通路的梯度，其余通路学习修正。')
p('移植前必须核对你自己的观测索引、归一化、激活函数和动作单位。不能把 52:78、11 或“绝对关节目标”直接套到增量动作模型。该初始化只作用于本例 Lift/Hold。','s')
p('BC：167 条成功轨迹、52888 帧；每阶段 4000 步，Adam LR=3e-4、eps=1e-8，batch=min(2048,训练帧数)，梯度裁剪 10。按完整环境划出约 10% 验证，每 200 步验一次，取最低验证 RMSE；仍必须另做闭环任务评估。')
p('BC 标签使用下一帧真实电机目标恢复实际受限动作，丢掉每轨迹末帧。损失按关节物理误差归一：手臂容差 0.002 rad、手指 0.005 rad。归一化只拟合训练轨迹；PPO 不更新观测统计。')
p('重新设置 initial_std/log_std：Lift 手臂 0.001 rad、手指 0.003 rad；Hold 手臂 0.0003 rad、手指 0.001 rad。网络动作 std=上述物理 std/action_scale；这属于 BC 初始化，不能只改 std 配置而保留不一致的旧 log_std。')
p('MC critic 校准：512 环境×800 控制步；阶段比例 [0,0,0.65,0.35]；使用带噪声 BC 策略和新奖励采完整阶段回报，γ=0.995，排除未观察到终点的尾段。冻结 actor、std 和归一化，校准前后逐位核对不变。')
p('critic：每阶段 2500 步；Adam LR=3e-4、eps=1e-8；batch≤4096；梯度裁剪 1；环境 ID%10==0 留作验证。value_mean=训练回报均值，value_scale=max(训练回报 std,0.5)；每 250 步验证取最好权重。再做本地 10 次 PPO 更新，验证后部署。')
h('⑥ Lift 奖励与探索：精确修改式')
p('记 W=物体重量（N），Bᵢ=第 i 手长指底托力，Sᵢ=有效掌+拇指侧撑力；clip=裁到[0,1]，i∈{左,右}。注意奖励、噪声、成功判定的归一化阈值不同。')
p('奖励：uᵢ=clip(Bᵢ/(0.35W))；sᵢ=clip(Sᵢ/(0.06W))。\nRobject′=Robject×[0.25+0.75×min(u)×min(s)]。\nRgrasp′=[0.025×mean(u)+0.025×mean(s)+0.010×mean(A)]×safe。\nRstable′=0.035×h×unload×min(u)×min(s)×pose×exp(-v/0.12-ω/0.7)×safe。')
p('Aᵢ=1/[1+(reachᵢ/0.045)²]；h=clip(1-|clearance-0.09|/0.18)；unload=clip(1-table_load/W)；pose=exp[-(max(xy_drift-0.14,0)/0.12)²-(yaw_error/0.7)²]/[1+(tilt/0.5)²]；safe=(body_force<2 N 且 arm_table_force<2 N)。单位：m、rad、m/s、rad/s。','s')
p('原 Robject=(0.050h+0.020×unload×h)×pose×safe。总奖励中替换 object/grasp/stable，并去掉原 thumb_clearance 项（旧负项权重 0.008）；只因本例成功条件允许掌+拇指侧撑，不能对任意模型盲删。保持碰撞、速度、动作限位、时间罚 -0.006、终端 +40/-3 等其余项；Hold 奖励不改。','s')
p('Lift 探索 std 因子：uₙ=minᵢ clip(Bᵢ/(0.25W))，sₙ=minᵢ clip(Sᵢ/(0.02W))，a=clip(clearance/0.035)×clip(1-table_load/W)；factor=1-0.7uₙsₙa ∈[0.3,1]。只在 Lift 生效；乘 std，不乘方差。Hold 仍用原因子，最低 0.5（侧撑归一化 0.04W）。')
h('⑦ 验收：原门槛不变，保留失败记录')
p('□ Lift：每侧 Sᵢ>0.015W、Bᵢ>0.07W，总底托>0.60W，每手≥1根长指有效；箱体最低点离桌>35 mm，桌面承力<0.05W；v<0.12 m/s、ω<0.7 rad/s，连续 25 步（50 Hz 下 0.5 s）。同时 xy_drift<0.22 m、|height_error|<0.15 m、tilt<0.35 rad、|yaw_error|<0.60 rad；body_force/arm_table_force 各<2 N、双手触桌力之和<3 N。')
p('□ Hold：150 步=3 s，至少143步有效，最长软接触间断≤5步；硬性离台/碰撞/姿态超限清空窗口。Hold 软 v<0.12、ω<0.8，硬 v<0.35、ω<2；硬 xy_drift<0.18 m、|height_error|<0.12 m、tilt<0.40 rad、|yaw_error|<0.70 rad；离台、桌面承力、碰撞阈值同上。不要误用旧 generic Hold 阈值。')
p('□ 固定开发集验证完整任务，无中途重置/物体辅助；本例独立256初态验收：确定性与重排完整成功均≥70%，条件 Lift≥80%，带噪声完整成功≥50%。重排仍是同一批初态，不是新增独立样本。保存可回退模型。')
p('本例结果：原同组开发0/256→修复218/256；独立初态200/256；后续窄范围开发251/256。只能证明组合方案有效，未逐项消融；原第三版 XY 总跨度约17/25.5 mm、Yaw约2.23°，不能直接承诺同学的模型或更大初态范围同样有效。','s')
p('复核源码：train_identity_bc_ppo_deploy.py；motor_identity_init.py；train_trajectory_bc.py（Ultra）；warmstart_identity_critic.py；align_lift_side_reward.py；Ultra/.../joint/ppo.py 与 holding.py。配套 TXT 和参数 JSON 包含路径/哈希。','s')
def header(c,doc):
 c.setFont('CN',22);c.setFillColor(colors.HexColor('#173447'));c.drawString(38,H-40,'第三版 PPO 抬升卡顿｜参数级检修单');c.setFont('CN',9);c.drawString(38,H-59,'适用基准：AR5 / Ultra 隐式 PD 200 Hz · 策略 50 Hz · 165维观测 / 26维动作 · 2026-11-28');c.setStrokeColor(colors.HexColor('#aebfc9'));c.line(W/2,42,W/2,H-78);c.setFont('CN',8);c.drawString(38,23,'A3 单页｜建议按原尺寸打印或放大阅读｜本单为已验证案例的复现与排查参考，未修改任何运行中训练。')
frames=[Frame(36,40,CW+10,H-120,id='left',leftPadding=2,rightPadding=8,topPadding=0,bottomPadding=0),Frame(W/2+15,40,CW+10,H-120,id='right',leftPadding=2,rightPadding=8,topPadding=0,bottomPadding=0)]
doc=BaseDocTemplate(str(OUT),pagesize=(W,H),title='第三版PPO抬升卡顿参数级检修单');doc.addPageTemplates(PageTemplate(id='two',frames=frames,onPage=header));doc.build(story)
OUT.with_suffix('.txt').write_text('第三版 PPO 抬升卡顿｜参数级检修单\n\n'+'\n\n'.join(plain)+'\n',encoding='utf-8');print(OUT)
