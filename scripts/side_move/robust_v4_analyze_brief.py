"""Explain V4 development briefs using actual stage losses and promotion gates."""
import argparse
import json
from pathlib import Path


def analyze(brief,previous=None):
    report=brief['new_domain'];promotion=brief['promotion']
    entered=report.get('entered',[0]*4);wins=report.get('stage_completions',[0]*4)
    losses=[('起点资格与接近',max(0,report['candidates']-entered[0]))]
    losses += [(name,max(0,n-w))for name,n,w in zip(['推送/接收','插入','抬升','保持'],entered,wins)]
    name,count=max(losses,key=lambda row:row[1])
    diagnosis=f'损失最多的环节为{name}：{count} 个候选未通过。'if count else '本轮所有候选均完成完整流程。'
    lines=['\n本轮分析\n',diagnosis+'各阶段条件成功率只描述到达者，总成功率包含起点与接近失败。']
    cells=[(int(key),row)for key,row in report.get('bins',{}).items()if row['candidates']]
    if cells:
        cell,row=min(cells,key=lambda item:item[1]['rate'])
        signs=['正'if cell&(1<<i)else'负'for i in range(3)]
        height=('、Z'+('正'if cell&8 else'负')+'向')if len(report.get('bins',{}))>8 else ''
        lines.append(f"最弱分区为 X{signs[0]}向、Y{signs[1]}向、Yaw{signs[2]}向{height}：{row['successes']}/{row['candidates']}＝{row['rate']:.1%}。")
    if promotion.get('stagnation_review'):
        review=promotion['stagnation_review']
        lines.append(f"连续 {review['no_best_improvement_for']} 轮无新最佳成绩，瓶颈为 {review['bottleneck']}，已记录参数复核：{review['action']}。")
    if promotion.get('rolled_back'):
        reason='当前扩展范围相对温和训练基线下降超过5个百分点'if promotion.get('gentle_anchor_drop',0)>.05 else '原范围回归'
        lines.append(reason+'触发保护，后续训练已恢复安全权重；本次评估结果对应回退前的检查点。')
    elif promotion.get('next_level',promotion['level'])>promotion['level']:
        lines.append('当前范围通过升档门槛，下一段开始扩大初始范围。')
    else:
        reasons=[]
        modern='rule' in promotion
        for failed,reason in [(promotion['coverage']<=.90 if modern else promotion['coverage']<.95,'起点覆盖率未超过 90%' if modern else '起点覆盖率不足 95%'),
                              (promotion['chain_rate']<=.90 if modern else promotion['chain_rate']<.80,'完整流程未超过 90%' if modern else '完整流程不足 80%'),
                              (not modern and promotion['worst_bin']<.70,'最差分区不足 70%'),
                              (promotion['old_drop']>.05,'原范围下降超过 5 个百分点'),
                              (not modern and promotion['streak']<3,'连续达标次数不足三次')]:
            if failed:reasons.append(reason)
        ready='最大范围开发门槛已达到，仍需保留测试'if promotion['level']>=(9 if modern else 3) else '当前档已达标，下一档起点覆盖仍需验收'
        if promotion.get('blocked_next_level'):reasons.append(f"下一档起点覆盖仅 {promotion['blocked_next_level']['coverage']:.1%}，需要改进接近路径")
        lines.append('保持当前范围：'+('；'.join(reasons)if reasons else ready)+'。')
    if previous:
        if previous['level']==brief['level']:
            delta=100*(report['success_rate']-previous['new_domain']['success_rate'])
            lines.append(f'同范围相对上一次简报变化 {delta:+.2f} 个百分点；这是开发集描述，不作为独立泛化结论。')
        else:lines.append('与上次简报的范围不同，成功率应分别解读。')
    motion=report.get('motion_metrics',{}).get('stages',{}).get('0')
    if motion:
        lines.append(f"推送阶段运动统计（50 Hz控制步采样，含失败轨迹）：箱速P95 {motion['box_speed_mps']['p95']:.3f} m/s，接触点速度P95 {motion['hand_contact_speed_mps']['p95']:.3f} m/s，单手合力P95 {motion['hand_force_weight_ratio']['p95']:.2f}倍箱重。温和程度需结合成功率和同范围基线比较。")
    lines.append('下一步先检查损失最多环节与最弱分区的轨迹。保留测试和真机表现需独立验证。')
    return '\n\n'.join(lines)+'\n'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--brief',type=Path,required=True);p.add_argument('--previous',type=Path)
    p.add_argument('--markdown',type=Path,required=True);a=p.parse_args()
    brief=json.loads(a.brief.read_text())
    previous=json.loads(a.previous.read_text())if a.previous else None
    with a.markdown.open('a')as out:out.write(analyze(brief,previous))
