from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig,axs=plt.subplots(1,2,figsize=(12,4.8))
names=['原参考','仅改右侧承托\n旧抬升动作','右侧承托与\n抬升联合改进'];vals=[[64,39,36,30],[64,48,3,3],[64,48,40,40]]
for name,v in zip(names,vals):axs[0].plot(range(4),v,marker='o',label=name)
axs[0].set_xticks(range(4),['Push','Insert','Lift','Hold']);axs[0].set_ylim(0,70);axs[0].set_ylabel('成功样本数 / 64',fontproperties=font);axs[0].set_title('同一开发样本池的全流程参考动作测试',fontproperties=font);axs[0].legend(prop=font);axs[0].grid(alpha=.2)
old=json.loads((r/'reports/torque-reference-development256-v3/result.json').read_text());new=json.loads((r/'reports/torque-reference-v7-liftv2-development256/result.json').read_text())
for i,(name,d) in enumerate([('原参考',old),('联合改进',new)]):
 axs[1].bar(i,d['success_rate']*100,color=['#9ca3af','#168083'][i]);axs[1].text(i,d['success_rate']*100+2,f"{d['successes']}/256",ha='center')
axs[1].set_xticks([0,1],['原参考','联合改进'],fontproperties=font);axs[1].set_ylim(0,100);axs[1].set_ylabel('完整任务成功率（%）',fontproperties=font);axs[1].set_title('256 个原训练起点：完整任务',fontproperties=font)
fig.text(.5,.025,'仅为本地动作参考的开发集结果，不是 PPO 策略成绩；原物理参数及成功判定保持不变。',ha='center',fontproperties=font,fontsize=10)
fig.tight_layout(rect=[0,.07,1,1]);out=r/'reports/figures/torque_reference_development_progress.png';fig.savefig(out,dpi=180);print(out)
