"""Plot the original PPO's native task timeline, with legacy timing intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt']='ar5-ppo-learning-timeline'
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
data=json.loads((root/'ppo-reference/ppo-timeline.json').read_text())
fig,axes=plt.subplots(5,2,figsize=(11,12),sharey=True,constrained_layout=True)
names=['Push / Receive','Open / Insert','Lift','Hold','Full chain']
for k,name in enumerate(names):
    records=data['evaluations'] if k<4 else data['chains']
    x=[r['elapsed_lower_seconds']/3600 for r in records]
    errors=[((r['elapsed_upper_seconds'] or r['elapsed_lower_seconds'])-r['elapsed_lower_seconds'])/3600 for r in records]
    values=[r['stages'][str(k)]['success_rate'] if k<4 else r['success_rate'] for r in records]
    for column,limit in enumerate((2,14)):
        axis=axes[k,column]
        axis.errorbar(x,values,xerr=[[0.]*len(x),errors],fmt='o-',markersize=3,lw=1,capsize=2,color='#277DA1')
        axis.set_xlim(0,limit);axis.set_ylim(-.03,1.04);axis.grid(alpha=.2)
        axis.axhline(.9,color='#999',ls=':',lw=.8)
        axis.axvspan(0,22.5/60,color='#F9844A',alpha=.16)
        axis.set_title(name,loc='left',fontsize=10)
        axis.spines[['top','right']].set_visible(False)
        if column==0:axis.set_ylabel('Native validation success')
for axis in axes[-1]:axis.set_xlabel('Recorded process time (hours)')
fig.suptitle('Historical PPO: early Holding success precedes the slow Push/Receive breakthrough',fontsize=12)
fig.supxlabel('Blue: recorded native validation. Horizontal bars bound legacy validation completion.\n'
    'Orange band: the previous 22.5-minute WM pilot. PPO collects 64 steps/update; WM collects 8.\n'
    'These are historical validation observations, not exact continuous convergence times.',fontsize=9)
fig.savefig(root/'ppo-learning-timeline.png',dpi=170)
svg=root/'ppo-learning-timeline.svg';fig.savefig(svg,metadata={'Date':None})
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
