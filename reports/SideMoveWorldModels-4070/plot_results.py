"""Recreate the static scientific summary from archived JSON, without simulation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
matplotlib.rcParams['svg.hashsalt'] = 'sidemove-world-model-study'

root = Path(__file__).resolve().parent
fits = json.loads((root/'fit/fit-report.json').read_text())
probe = json.loads((root/'fresh/fresh-direction-report.json').read_text())
variants = ['shared_balanced','private_full','private_matched']
labels = ['Shared (2.69M)', 'Private full (10.77M)', 'Private matched (2.74M)']
colors = ['#277DA1','#F9844A','#43AA8B']
stages = ['Push/Receive','Open/Insert','Lift','Hold']
fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), constrained_layout=True)
for index, (variant, label, color) in enumerate(zip(variants, labels, colors)):
    rows = [r for r in fits if r['variant']==variant]
    values = np.array([[r['final_by_stage'][str(k)]['wm_val_position_rollout_rmse']*1000 for k in range(4)] for r in rows])
    locations = np.arange(4)+(index-1)*.24
    axes[0].bar(locations, values.mean(0), .22, yerr=values.std(0,ddof=1), color=color, label=label,
                error_kw=dict(lw=1,capsize=2), alpha=.8)
    for values_seed in values: axes[0].scatter(locations,values_seed,color=color,edgecolors='black',linewidths=.4,s=20,zorder=4)
    conditions=[c for c in probe['conditions'] if c['condition']['direction']=='model' and c['condition']['variant']==variant]
    changes=np.array([[c['stages'][str(k)]['dense_plus_change']['mean']*1000 for k in range(4)] for c in conditions])
    axes[1].bar(locations,changes.mean(0),.22,yerr=changes.std(0,ddof=1),color=color,alpha=.8,
                error_kw=dict(lw=1,capsize=2))
    for values_seed in changes: axes[1].scatter(locations,values_seed,color=color,edgecolors='black',linewidths=.4,s=20,zorder=4)
axes[0].set_title('Fixed native data: prediction error',loc='left',fontsize=12)
axes[0].set_ylabel('8-step position coordinate RMSE (mm)')
axes[0].legend(ncol=3,fontsize=9,frameon=False)
axes[1].set_title('Fresh native processes: effect of the suggested local action-bias step',loc='left',fontsize=12)
axes[1].set_ylabel('Change in native 8-step dense return (x 0.001)')
axes[1].axhline(0,color='#444',linewidth=.8)
for axis in axes:
    axis.set_xticks(range(4),stages)
    axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axis.spines[['top','right']].set_visible(False)
fig.suptitle('SideMove: prediction accuracy and native short-horizon update effects',fontsize=12)
fig.supxlabel('3 model-fitting seeds; points are seed results, error bars are across-seed SD.\n'
              'Native probe: 128 held-out starts/skill, identical frozen policy/critic, RMS step 0.15 action std.\n'
              'Local diagnostic; long-horizon policy success must be measured separately.',fontsize=9)
fig.savefig(root/'world-model-comparison.png',dpi=180)
svg=root/'world-model-comparison.svg'
fig.savefig(svg, metadata={'Date':None})
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
