from pathlib import Path
import torch,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parents[1];font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(11,5))
for ax,profile,transition in zip(axes,['Ultra','torque'],[2,1]):
 ck=torch.load(R/profile/'frozen/latest.pt',map_location='cpu',weights_only=False);names=ck['manifest'].get('robot_joint_names') or torch.load(R/'Ultra/frozen/latest.pt',map_location='cpu',weights_only=False)['manifest']['robot_joint_names'];cnt=int(ck['bank']['policy_count'][transition]);actual=ck['bank']['policy'][transition,:cnt];ready=np.array(ck['manifest']['stage_ready']) if 'stage_ready' in ck['manifest'] else None
 # Ready is a named physical joint-action target in the original model.
 means=[]
 for side,ix in [('L',4),('R',17)]:
  q=actual[:,names.index(side+'_joint5')].numpy();ax.hist(q,bins=35,alpha=.6,label=f'{side} 真实前序终态')
 ready_values={profile:[(float(ck['manifest']['ready'][transition][j]),side) for side,j in [('L',4),('R',17)]]}
 for value,side in ready_values[profile]:ax.axvline(value,color='#bd3030' if side=='L' else '#9854aa',linestyle='--',label=f'{side} 下一阶段预设目标')
 ax.axvline(-3.1067,color='black',lw=1);ax.axvline(3.1067,color='black',lw=1);ax.set_xlim(-3.35,3.35);ax.set_xlabel('腕部第5关节角度（rad）');ax.set_title(profile+('：插入→抬升' if transition==2 else '：推送→插入'));ax.legend(fontsize=8);ax.grid(alpha=.15)
axes[0].set_ylabel('状态数量');fig.suptitle('真实阶段交接与预设目标存在角度分支差异；硬限位不能用 2π 环绕消除');fig.tight_layout();fig.savefig(R/'reports/figures/stage_branch_discontinuity.png',dpi=170)
rows=[]
for u in [25,50,75,100,125]:
 d=json.loads((R/f'reports/ppo-bilateral-seed20261127/eval-{u}.json').read_text());v=d['stages']['2'];rows.append((u,v['successes'],v['candidates']))
fig,ax=plt.subplots(figsize=(9,4.8));ax.plot([r[0]for r in rows],[100*r[1]/r[2]for r in rows],'-o',label='单独抬升：旧预设初态');ax.scatter([100],[0],marker='X',s=100,color='#c03434',label='完整流程：0/128（更新100）');ax.axhline(0,color='gray',lw=.7);ax.set_ylim(-3,103);ax.set_xlabel('本地新增 PPO 更新数');ax.set_ylabel('原始成功条件通过率（%）');ax.set_title('独立抬升改善不能替代真实完整流程验证');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(R/'reports/figures/isolated_vs_chain.png',dpi=170)
print(rows)
