"""Scientific figures from measured traces only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'reports/figures';out.mkdir(exist_ok=True)
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'figure.dpi':140,'savefig.dpi':180})
from matplotlib import font_manager
font_manager.fontManager.addfont(font.get_file())
colors=['#176b9a','#e49135']
fig,axes=plt.subplots(1,2,figsize=(11,5.8),sharey=True)
for ax,name,title in zip(axes,['baseline-ultra','baseline-torque'],['Ultra 原策略（第2800轮）','Torque 原策略（第1700轮）']):
 d=json.loads((ROOT/'reports'/name/'analysis.json').read_text());items=list(d['conditions'].items());labels=[k for k,v in items];vals=[100*v['pass_fraction'] for k,v in items]
 ax.barh(labels,vals,color=[colors[1] if 'side' in k else colors[0] for k in labels]);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_title(title);ax.set_xlabel('存活采样时刻的独立条件达标比例（%）');ax.grid(axis='x',alpha=.2)
 for i,v in enumerate(vals):ax.text(v+1,i,f'{v:.1f}',va='center',fontsize=8)
fig.suptitle('独立条件通过率：条件同时连续达标才算成功');fig.tight_layout();fig.savefig(out/'baseline_predicate_rates.png');plt.close(fig)
d=np.load(ROOT/'reports/baseline-ultra/trace.npz');time=np.arange(len(d['alive']))*.02
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
for i,label in enumerate(['左手','右手']):
 rate=(d['side_support_load'][...,i]>.015*d['weight']).mean(1)
 axes[0].plot(time,rate*100,color=colors[i],label=label)
 axes[1].plot(time,d['palm_gap'][...,i].mean(1)*1000,color=colors[i],label=label)
axes[0].set_ylabel('侧向支撑达标样本（%）');axes[0].legend();axes[1].set_ylabel('掌面间隙均值（mm）');axes[1].axhline(0,color='grey',ls='--',lw=1)
axes[2].plot(time,d['clearance'].mean(1)*1000,label='整箱最低点离桌高度',color=colors[0]);axes[2].axhline(35,color=colors[1],ls='--',label='高度门槛 35mm');axes[2].set_ylabel('离桌高度（mm）');axes[2].set_xlabel('时间（秒）');axes[2].legend()
for ax in axes:ax.grid(alpha=.2)
fig.suptitle('箱子已离桌，但左侧持续支撑未建立（64个样本）');fig.tight_layout();fig.savefig(out/'baseline_lift_timeline.png');plt.close(fig)
matched=ROOT/'reports/matched-inward-probe-ultra/result.json'
if matched.exists():
 rows=json.loads(matched.read_text())['matched_groups'];fig,ax=plt.subplots(figsize=(10,4.8));x=np.arange(8);v=[r['successes']/r['candidates']*100 for r in rows]
 ax.bar(x,v,color=[colors[0]]+[colors[1]]*7);ax.set_xticks(x,['原策略','冻结目标','+5mm','+10mm','+15mm','+20mm','+25mm','+30mm']);ax.set_ylabel('按原条件抬升成功率（%）');ax.set_ylim(0,105)
 for i,r in enumerate(rows):ax.text(i,v[i]+2,f"{r['successes']}/{r['candidates']}",ha='center')
 ax.set_title('配对物理干预：每组相同的64个初始状态（诊断，非已训练策略）');fig.tight_layout();fig.savefig(out/'matched_physical_probe.png');plt.close(fig)
print(out)
