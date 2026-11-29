from pathlib import Path
import sys,json,hashlib
R=Path('/home/aaa/workspace/sidemove-lift-recovery-20261127');sys.path.insert(0,str(R/'report-tools'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11})
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT
pdfmetrics.registerFont(TTFont('CN','/usr/share/fonts/truetype/arphic/uming.ttc',subfontIndex=0))
D=R/'reports';F=D/'figures';V=json.loads((D/'native-final-verification-v1/verification.json').read_text())['all_results'];Q=json.loads((D/'native-first-server-continuation-quality.json').read_text());C=json.loads((D/'critic-initialization-actual-predictions.json').read_text())
# Evidence-driven figures. Distinct cohorts shown separately; no interpolated learning curve.
fig,axs=plt.subplots(1,2,figsize=(11,3.6));ax=axs[0];vals=[0,218,200,220,148];labels=['原策略\n开发集','修复策略\n开发集','保留集\n确定性','同保留集\n重排复测','同保留集\n随机动作'];bars=ax.bar(range(5),[x/256*100 for x in vals],color=['#8b95a5','#287d9c','#2c9b7c','#77b9a4','#e4a14d']);ax.set_xticks(range(5),labels);ax.set_ylim(0,110);ax.set_ylabel('完整流程成功率 (%)');ax.set_title('本地固定候选策略验证：每组 256 个初态')
for b,n in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{n}/256',ha='center',fontsize=9)
ax=axs[1];ax.plot(range(4),V['original-development']['stage_completions'],'o-',label='原策略 / 开发集');ax.plot(range(4),V['candidate-disjoint-mean']['stage_completions'],'o-',label='修复策略 / 保留集');ax.set_xticks(range(4),['Push','Insert','Lift','Hold']);ax.set_ylim(0,275);ax.set_title('阶段完成数量：瓶颈集中在 Lift');ax.legend(fontsize=9);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/'native_report_outcomes.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,3.3));keys=['left_under','right_under','left_side','speed','spin'];labs=['左手底托','右手底托','左手侧撑','线速度','角速度'];x=list(range(5))
for off,key,label,col in [(-.19,'original-development','修复前','#8b95a5'),(.19,'candidate-development','修复后','#2c9b7c')]:axs[0].bar([i+off for i in x],[V[key]['diagnostics']['2']['conditions'][k]*100 for k in keys],.38,label=label,color=col)
axs[0].set_xticks(x,labs);axs[0].set_ylabel('Lift 存活时间步中的条件通过率 (%)');axs[0].legend();axs[0].set_ylim(0,115)
for off,key,label,col in [(-.18,'fresh_BC_critic','未校准价值网络','#8b95a5'),(.18,'MC_initialized_critic','完整回报校准后','#2c9b7c')]:axs[1].bar([i+off for i in range(2)],[C[key][str(k)]['return_RMSE'] for k in [2,3]],.36,label=label,color=col)
axs[1].set_xticks([0,1],['Lift','Hold']);axs[1].set_ylabel('价值预测 RMSE（越低越好）');axs[1].legend();fig.tight_layout();fig.savefig(F/'native_report_diagnostics.png',dpi=180);plt.close(fig)
OUT=Path('/home/aaa/桌面/6号卡_跳出抬升局部最优_全流程分析与PPO改进报告.pdf')
styles={
 'title':ParagraphStyle('title',fontName='CN',fontSize=24,leading=34,textColor=colors.HexColor('#14344b'),spaceAfter=18),
 'h':ParagraphStyle('h',fontName='CN',fontSize=17,leading=24,textColor=colors.HexColor('#14647d'),spaceAfter=12),
 'sub':ParagraphStyle('sub',fontName='CN',fontSize=12,leading=18,textColor=colors.HexColor('#14647d'),spaceBefore=9,spaceAfter=6),
 'body':ParagraphStyle('body',fontName='CN',fontSize=10.5,leading=17,spaceAfter=9,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CN',fontSize=8.4,leading=12,spaceAfter=6,wordWrap='CJK')}
story=[]
def p(t,style='body'):story.append(Paragraph(t,styles[style]))
def title(t):p(t,'h')
def sub(t):p(t,'sub')
def pic(name,width=490):
 from PIL import Image as PILImage
 f=F/name;w,h=PILImage.open(f).size;story.append(Image(str(f),width=width,height=width*h/w));story.append(Spacer(1,7))
def table(rows,widths):
 data=[[Paragraph(str(c),styles['small']) for c in row] for row in rows];t=Table(data,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4eff3')),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#c3d3dc')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.append(t);story.append(Spacer(1,10))
def page():story.append(PageBreak())
p('6 号卡：跳出抬升局部最优','title');p('阶段衔接修复、PPO 调整与完整流程验证','h')
p('实验对象：SideMove / Ultra Native PD · AR5 双臂灵巧手仿真<br/>报告日期：2026 年 11 月 28 日<br/>范围：仅 6 号卡；涵盖前期瓶颈、干预过程、后期验证及持续训练。')
sub('已经解决了什么')
p('原策略在同一组 256 个开发初态上，完整流程成功数为 0；修复策略为 218。与开发初态分离的 256 个保留初态上，完整流程成功 200 次（78.1%），条件抬升成功率为 219/251（87.3%）。部署到 6 号卡后，恢复更新第 50 次的开发集评估达到 245/256（95.7%）。这表明原先卡在抬升的流程已在本仿真协议下被打通，仍有失败案例。')
p('核心问题是阶段之间的动作目标不连续，以及训练状态与真实前序状态不匹配；奖励与接触判据的偏差、初始价值估计失准进一步阻碍了修复。有效方案是连续动作初始化、真实前序状态训练、价值网络校准和保守 PPO 更新的组合。')
pic('native_report_outcomes.png')
p('读图提示：开发集用于方案选择；保留集用于后续确认。重排复测使用同一批 256 个保留初态，不能当成新增 256 个独立样本。服务器 95.7% 为开发集结果，不能替代保留集泛化结论。','small')
page();title('01｜任务与判定：先明确真正要完成的动作')
p('任务从原始 Push 初态出发，依次完成 Push（推移）、Insert（插入承托）、Lift（双手抬升）、Hold（悬空稳定保持）。完整流程评估不中途重置，不通过写入物体位姿帮助完成动作。阶段由物理条件触发，而非到了某个固定步数就强行切换。')
table([['项目','本实验约束'],['控制与模型','165 维观测、26 维绝对关节目标动作、4 个独立策略；隐式 PD 物理步频 200 Hz，策略频率 50 Hz。'],['抬升几何','箱体考虑姿态后的最低点离桌超过 35 mm；桌面对箱体的支撑力低于重量的 5%。'],['双手接触','每侧掌/拇指侧撑超过重量 1.5%；每手长指底托超过 7%，总底托超过 60%，每侧至少有一根长指有效承托。'],['稳定与安全','Lift 速度小于 0.12 m/s、角速度小于 0.7 rad/s；保留姿态、漂移和碰撞约束；全部条件连续通过 25 步（0.5 秒）。'],['最终 Hold','真实 150 步（3 秒）窗口内至少 143 步有效，连续软条件失效不超过 5 步；硬性安全条件违规会重置保持窗口。']], [105,385])
sub('为什么不能只看离桌高度或单阶段成功率')
p('离桌并不等于合格抬升：一只手或手臂侧面暂时托起箱体，可能有高度变化，但双手底托、侧撑、速度或碰撞约束不满足。单独从人工挑选的良好 Lift 初态开始，也不能证明前面的 Insert 策略能够把机器人带到这种状态。')
sub('本次没有通过放宽指标制造成功')
p('连续抬升判定仍为 25 步，侧撑阈值仍为 1.5%，没有改为 15 步或 1.0%；也没有更改质量、摩擦、驱动力上限、碰撞体或控制频率。修改集中在策略初始化、训练状态、奖励一致性和 PPO 更新方式。')
p('本报告讨论的是约 1 kg 箱体的训练仿真配置及其既有随机化，不应与此前其他翻箱演示的质量、尺寸和任务混用。仿真成功尚不代表真实硬件已验证。','small')
page();title('02｜前期不足：从失败现象追到动作不连续')
sub('证据一：卡住的位置确实是 Insert → Lift')
p('原策略开发集 256 次完整流程中，Push 完成 256 次、Insert 完成 250 次，但 Lift 完成 0 次，Hold 无人进入。原策略 Lift 阶段平均停留约 350 个控制步（约 7 秒），合格连续时长最大为 0。不是普遍进不了 Lift，而是进去后不能同时满足物理条件。')
sub('证据二：左手底托持续缺失，但不能据此断言左手硬件无效')
p('在真实完整流程的 Lift 存活时间步中，左手底托条件通过率仅约 0.39%，右手约 72.3%；长指承托组合条件约 0.074%。左侧是显著瓶颈。检查碰撞体、刚体匹配和接触响应后，没有发现足以解释这种持续失败的“左手没有碰撞或传感器失效”；后续同模型可实现双手承托，是进一步的功能性证据。')
sub('证据三：新阶段给出了跨关节分支的目标')
p('真实 Insert 结束时左腕 J5 约为 −2.98 rad，而旧 Lift/Hold 的参考姿态在正角度分支（约 +2.9 rad）。该关节有约 ±3.1067 rad 的硬限位，不能直接把两者视作可自由绕转的等价角度。新阶段一开始就试图离开当前接触构型，造成左手承托丢失。')
table([['相同的 167 个开发集首帧观测','旧策略','连续初始化后'],['左 J5 目标跳变量中位数','5.6565 rad','0.0000386 rad'],['左 J5 最大目标跳变量','5.8973 rad','0.0001895 rad'],['所有关节最大目标跳变量','5.8973 rad','0.001342 rad']], [260,115,115])
p('这里测量的是目标命令跳变，不是物理关节瞬间转动了 5.6 rad。167 个观测来自成功参考轨迹的开发样本，用于同输入机制诊断，不是独立成功率验证。','small')
sub('为何继续多训或加大 minibatch 难以直接解决')
p('更大的 batch 只能改变梯度估计与吞吐，不能自动消除动作映射中的分支冲突。策略反复在错误接触构型附近收集失败数据，缺少完整成功轨迹；即使短暂离桌获得部分奖励，也难学到连续稳定的双手承托。称其为“局部最优”是对这种停滞现象的操作性描述，尚非数学上的局部极值证明。')
page();title('03｜为何只改奖励不够：失败尝试与第二层瓶颈')
p('早期改进双侧接触奖励并恢复探索后，单独 Lift 测试曾从 0/64 改善到 44/64，另一分支达到 47/64；但检查真实完整流程时仍为 0/128。这一失败结果很关键：单阶段学会抬升，不等于能接住前一阶段留下的真实姿态。')
pic('native_report_diagnostics.png')
p('左图是存活时间步的条件通过率，不是“每次失败唯一原因”的占比；正常接近与抬升过程也包含未达标时间步。右图使用同一组环境划分的验证数据比较价值预测，误差下降支持价值校准有效。','small')
sub('奖励已有高度和稳定项，问题在于目标不够一致')
p('原实现已有高度进展和角速度相关稳定塑形，不能说“漏了高度奖励”。但成功判定允许掌或拇指的有效侧撑，原塑形对这些接触形式的鼓励不完全一致；缺少双侧支撑时也可能获得部分物体进展收益。因此改善高度奖励的支撑依赖性，比单纯把高度权重加大更有针对性。')
sub('价值网络失准使新的好动作难以被正确评价')
p('行为克隆得到有效动作后，未校准的价值网络仍接近零预测。Lift 验证回报均值约 9.46，旧价值预测仅 0.23；Hold 回报均值约 30.71，预测约 −0.71。PPO 依赖价值估计形成优势和更新方向，这种偏差会加大刚恢复策略的学习不稳定性。')
p('用完整轨迹回报初始化价值网络后，Lift RMSE 从 17.36 降至 8.62，Hold 从 33.98 降至 6.01。同一开发协议下，随后 10 次 PPO 更新的完整成功数由未校准分支的 165/256 提升到校准分支的 214/256。该单种子对照支持校准方案，但不足以量化每一项修改的独立因果贡献。')
page();title('04｜改进实现：把成功接触轨迹变成可训练策略')
table([['步骤','具体修改与作用'],['1. 连续物理参考','从真实 Insert 结束状态出发搜索机器人关节轨迹，保持负角度分支；只控制机器人，不抬动物体。CEM 参考完整流程开发测试达到 167/256，证明当前物理模型下确有可行路径。'],['2. 行为克隆初始化','利用 167 条完整成功参考的 52,888 帧数据初始化 Lift/Hold。Push/Insert 参数保留不变；闭环开发验证达到 175/256。参考轨迹可行与策略能闭环执行分别验证。'],['3. 保持前序电机目标','在原 MLP 内保留 26 条通道传递观测中已有的前一时刻电机目标，其余通道学习修正量。推理仍是原 165 维输入、26 维绝对目标输出，不增加外部动作控制器。'],['4. 修正训练起点','Lift 训练重放真实 Insert 终点；Hold 使用通过原 3 秒保持要求的合格状态。避免只从过于理想的孤立阶段状态学习。完整评估仍从 Push 起点连贯执行。'],['5. 校准价值网络','采集完整阶段轨迹的 Monte Carlo 回报，按环境划分拟合和验证；校准时 actor、噪声与归一化保持逐位不变。未观察到终点的轨迹尾段不冒充完整回报。'],['6. 约束 PPO 更新','降低初始学习率、每批训练次数和 KL 目标；已建立双手支撑及离桌时降低动作噪声，保留非零探索。随后用原判定持续验证完整流程。']], [95,395])
sub('奖励修改的实际形式')
p('将每侧有效侧撑归一化为 s，将每侧底托归一化为 u（均限制在 0～1）。新的物体进展项为：原物体项 × [0.25 + 0.75 × min(s) × min(u)]。无有效双侧支撑时仅保留四分之一，充分支撑时恢复原物体项。它不是“离桌就满额奖励”，也没有额外加入站在桌上刷接触分的常数奖励。')
p('抓取与稳定项使用和成功判定一致的有效侧撑信号，并移除与已允许拇指支撑冲突的塑形项；稳定项继续依赖高度、卸载、双手支撑、姿态、速度和角速度。修改的是训练奖励，不是成功门槛。')
p('该方法包含搜索参考和监督初始化，属于原四策略架构上的恢复训练变体；不应称为“仅调整一个 PPO 超参数”或“完全从零的原版复现”。','small')
page();title('05｜训练参数与后期结果：为什么可以持续学下去')
p('冻结原配置中，Lift 初始 actor 学习率为 5×10⁻⁵，Hold 为 1×10⁻⁵，每批 5 epochs，目标 KL 0.025；恢复训练两阶段初始学习率设为 3×10⁻⁶，epochs 降至 3，目标 KL 降至 0.02。这样减少每次更新对已获得成功接触的扰动。')
table([['项目','恢复训练设置','作用'],['服务器采样与批次','4096 环境；minibatch 8192；rollout 64 步','保证采样规模；非本次突破的单独解释。'],['更新幅度','actor 初始 LR 3×10⁻⁶；最低 10⁻⁸；每批 3 epochs；目标 KL 0.02','限制对已验证接触动作的破坏；运行中可自适应降低学习率。'],['回报参数','γ=0.995；GAE λ=0.95','保留较长时间收益估计，未以缩短任务换取成功。'],['接触期探索','已建立底托、侧撑和离桌时，Lift 噪声因子最低 0.3','减少成功接触被随机动作打散，同时保留探索。'],['更新对象','保留 Push/Insert；优化 Lift/Hold','集中修复瓶颈，并保护已可用的前序阶段。']], [100,190,200])
p('后期能够成功的逻辑链是：连续目标保住接触 → 真实前序状态让训练覆盖实际交接 → 参考轨迹和行为克隆提供可达成功行为 → 奖励让稳定双手支撑更有利 → 价值网络识别长时成功回报 → 小步 PPO 在有效行为附近继续改进。每个环节都对应前期发现的一个具体障碍。')
table([['评估阶段','成功数','解释'],['本地同组开发初态：原策略 → 修复','0 → 218 / 256','同初态、同物理与成功门槛的完整流程比较。'],['本地保留集：确定性动作','200 / 256（78.1%）','与开发初态分离；Lift 条件成功率 219/251。'],['同一保留集重排复测','220 / 256（85.9%）','不是新独立样本，反映复测与仿真排列差异。'],['同一保留集随机动作','148 / 256（57.8%）','训练噪声下仍可成功，但鲁棒性明显低于确定性。'],['服务器部署前预检','209 / 256（81.6%）','4096 个物理环境中评分开发 256 个。'],['服务器恢复更新 50 / 全局 3373','245 / 256（95.7%）','开发集完整流程，证明后续 PPO 没有立即破坏恢复策略。']], [180,125,185])
p('本地开发验证的 218/256 使用 256 个物理环境；训练内开发评估 214/256 使用 2048 个物理环境。服务器使用 4096 个物理环境。这些结果不是同一个实验配置下的严格连续学习曲线，报告不对它们插值绘制“平滑提升”。','small')
page();title('06｜动作结果与剩余失败：完成了什么，仍缺什么')
pic('same_episode_before_after.png')
p('图示来源：记录到的机器人关节状态与箱体姿态，结合机器人碰撞几何重建的同一开发初态对比；不是实机照片，也不是保留集总体结果。右侧为恢复过程中的行为克隆策略成功样例，不能单独代表最终 PPO 的成功率。','small')
sub('为什么说瓶颈已经被实质突破')
p('成功不是箱体短暂离桌：最终候选在独立于开发初态的保留集上完成了连续 Push→Insert→Lift→Hold，并通过原抬升与 3 秒保持要求。完整流程中没有中途重置或物体写入帮助。服务器后续训练又在开发集完成了 245 次完整任务，而不只是累计了一批孤立 Lift 成功。')
sub('哪些不足仍然存在')
p('保留集确定性首次验证仍有 56/256 未完成，带训练噪声时有 108/256 未完成。未完成数包括超时和未进入后续阶段等情况，不应简单与日志的 failures 字段混同。复测从 78.1% 到 85.9% 的波动也说明结果对执行排列或仿真随机性仍有敏感性。')
p('部署早期的逐例诊断表明，一部分后续 Hold 停滞仍由非手部碰撞或左手底托中断导致；这类问题需要结合具体失败轨迹继续优化。所有存活时间步的条件通过率只能定位关注点，不能直接推导每个条件造成失败的因果比例。')
sub('证据边界')
p('尚未完成多训练种子的重复实验，也未逐项拆分连续初始化、奖励、课程与 PPO 参数的贡献；目前结论是组合方案有效。保留集来自既有初态库的分离子集，不等于全新物体、未知摩擦或任意实机初态。旧 2800 轮策略是冻结对照基线，不应把它的 0/256 当作停机前 3323 轮策略的实测结果。')
page();title('07｜部署记录、复核入口与后续跟踪')
p('原 6 号卡训练在第 3323 轮保存并归档后，由已完成本地验证的恢复策略接替。恢复更新计数与历史轮次分开记录：全局轮次 = 3323 + recovery_update。初始候选已在本地完成 10 次恢复更新；服务器继续训练至总预算 6000 轮，并非额外训练 6000 轮。')
p('最近一次直接核查快照：2026-11-28 00:18:55，全局第 3423 轮，训练进程 PID 897854。该训练约占用 5.85 GiB 显存。该时间为状态快照，并非报告阅读时的实时值；报告中的最新已核对开发评估为恢复第 50 次更新。')
p('训练输出目录（服务器）：','small');p('/home/shizhanxu/sidemove-lift-recovery-20261127/native-v1/<br/>outputs/ultra-native-pd-lift-recovery-v1','small')
table([['本地证据文件（均相对工作目录）','用于核对'],['reports/native-final-verification-v1/verification.json','完整流程对照、保留集、重排和随机动作结果。'],['reports/paired-handoff-target-audit.json','同输入下动作目标跳变、前两阶段参数未改变。'],['reports/critic-initialization-actual-predictions.json','实际价值预测与完整回报误差。'],['reports/lift-side-reward-audit.json','奖励一致性和原成功函数审计。'],['reports/native-first-server-continuation-quality.json','服务器更新 50 的开发评估与后续运行快照。'],['transfer/native-handover.json','原训练归档、接替进程与部署记录。'],['scripts/train_identity_bc_ppo_deploy.py','恢复训练、状态来源、参数与保护机制。']], [330,160])
p('本地工作目录：/home/aaa/workspace/sidemove-lift-recovery-20261127','small')
p('已验证候选 model-10.pt 的 SHA-256：<br/>e0122c4c93fa56821332c94e6a33ee31f1c9e<br/>9e7be182f3375912a0033b4bc59','small')
sub('后续怎样判断训练继续有效')
p('同时观察固定保留初态上的完整成功率、带噪声成功率、逐阶段停留时间与失败条件持续时长。开发集升高不能自动替代保留集验证；训练中累计成功次数不能当作独立测试成功率。保存已验证策略作为回退点，只有经过相同完整流程门槛验证的新检查点才视为进一步改进。')
p('本报告只覆盖 6 号卡。所有百分比均由实际记录计数计算；图表没有补造缺失数据。报告生成不修改正在进行的训练。','small')
def footer(c,doc):
 c.setStrokeColor(colors.HexColor('#cbd9df'));c.line(48,42,547,42);c.setFont('CN',8);c.setFillColor(colors.HexColor('#637987'));c.drawString(48,28,'SideMove · GPU 6 · 仿真实验全流程分析 · 2026-11-28');c.drawRightString(547,28,str(doc.page))
doc=SimpleDocTemplate(str(OUT),pagesize=(595.28,841.89),rightMargin=50,leftMargin=50,topMargin=44,bottomMargin=54,title='6号卡：跳出抬升局部最优——全流程分析与PPO改进',author='SideMove 实验记录')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
