from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
r=Path(__file__).resolve().parents[1];d=json.loads((r/'reports/initial-pose-domain-randomization-audit.json').read_text())['Torque']['seeds'];f=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');fig,ax=plt.subplots(1,2,figsize=(11,4));ax[0].bar(['X','Y','Z'],d['xyz_span_mm'],label='箱子相对机器人');ax[0].bar(['X','Y','Z'],d['box_relative_table_xyz_span_mm'],label='箱子相对桌面');ax[0].set_ylabel('总跨度（mm）',fontproperties=f);ax[0].legend(prop=f);ax[0].set_title('5号卡：实际初始位置库，256个样本',fontproperties=f);ax[1].bar(['Roll','Pitch','Yaw'],d['rpy_span_deg']);ax[1].set_ylabel('总跨度（度）',fontproperties=f);ax[1].set_title('初始箱体姿态覆盖',fontproperties=f);fig.tight_layout();fig.savefig(r/'reports/figures/torque_initial_pose_dr.png',dpi=170)
