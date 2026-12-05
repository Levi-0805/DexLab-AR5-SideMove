"""Write a user-readable brief without substituting training reward for success."""
from pathlib import Path


def write_brief(path, iteration, report, old, promotion):
    entered = report.get('entered', [0]*4)
    completed = report.get('stage_completions', [0]*4)
    rows = ['| 阶段 | 到达样本 | 成功样本 | 条件成功率 |', '|---|---:|---:|---:|']
    for name, n, win in zip(['推送/接收','插入','抬升','保持'], entered, completed):
        rate = f'{100*win/n:.1f}%' if n else '未到达'
        rows.append(f'| {name} | {n} | {win} | {rate} |')
    text = (f'第四版第 {iteration} 轮开发评估\n\n'
            f"当前范围等级：{promotion['level']}；完整流程：{report['success_rate']:.1%}；"
            f"最差空间分区：{promotion['worst_bin']:.1%}；原范围回归：{old['success_rate']:.1%}。\n\n"
            + '\n'.join(rows) + '\n\n'
            f"原范围相对父模型变化：{-promotion['old_drop']:+.1%}；"
            f"本轮是否回退权重：{'是' if promotion['rolled_back'] else '否'}。\n\n"
            '统计包含初始化被拒绝的候选；条件阶段成绩仅针对到达该阶段的样本。'
            '这是用于选择模型的开发集结果；保留测试集、定位误差和真机表现尚不能由此推断。\n')
    Path(path).write_text(text)
