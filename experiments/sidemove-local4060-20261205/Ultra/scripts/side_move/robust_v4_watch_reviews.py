"""Publish Chinese stagnation reviews without using a GPU or changing training."""
import argparse
import json
import time
from pathlib import Path


def render(review):
    names=['起点与接近','推箱/接箱','插入','抬升','保持']
    rows=['| 环节 | 未通过候选数 |','|---|---:|']
    rows += [f'| {name} | {loss} |'for name,loss in zip(names,review['losses'])]
    weights=review.get('reset_stage_weights')
    action=('起点或接近是主要瓶颈，需要检查几何和路径，PPO 阶段采样比例保持原值。' if weights is None else
            '新的四阶段起点采样比例：'+ ' / '.join(f'{w:.0%}' for w in weights)+'。这些是训练采样比例，不是成功率。')
    if review.get('requires_structural_review'):
        action+=' 已标记需要检查轨迹、接触或控制结构，不能将继续增加轮数视为已解决。'
    return (f"第四版停滞复核：第 {review['iteration']} 轮，范围等级 {review['level']}\n\n"
            f"连续 {review['no_best_improvement_for']} 轮没有刷新最佳完整流程成功率。"
            f"最佳 {review['best_rate']:.2%}，本次 {review['current_rate']:.2%}。\n\n"
            +'\n'.join(rows)+'\n\n'+action+'\n\n所有成功率来自开发集，下一次评估检查调整是否有效。\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--once',action='store_true');a=p.parse_args()
    while True:
        for path in a.output.glob('stagnation-review-*.json'):
            target=path.with_suffix('.md')
            if not target.exists():
                temporary=target.with_suffix('.tmp')
                temporary.write_text(render(json.loads(path.read_text())))
                temporary.replace(target)
        if a.once or (a.output/'completed.json').exists():break
        time.sleep(30)
