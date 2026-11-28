"""User-directed >90% advancement and per-domain 500-update stagnation review."""

THRESHOLD = .90
STALL_UPDATES = 500


def qualifies(rate, old_drop, coverage):
    return rate > THRESHOLD and old_drop <= .05 and coverage >= .95


def observe(history, level, iteration, report):
    """Track actual best full-chain rate; changing levels cannot mask stagnation."""
    key = str(level)
    row = history.setdefault(key, dict(entered_at=iteration, best_rate=-1.,
                                      best_at=iteration, reviewed_at=iteration, reviews=0))
    rate = report['success_rate']
    if rate > row['best_rate']:
        row.update(best_rate=rate, best_at=iteration)
    stalled = (rate <= THRESHOLD and
               iteration-max(row['best_at'], row['reviewed_at']) >= STALL_UPDATES)
    if not stalled:
        return None
    entered = report.get('entered', [0]*4)
    completed = report.get('stage_completions', [0]*4)
    losses = [max(0, report['candidates']-entered[0])]
    losses += [max(0, n-w) for n,w in zip(entered, completed)]
    bottleneck = max(range(5), key=lambda i: losses[i])
    row.update(reviewed_at=iteration, reviews=row['reviews']+1)
    weights = None
    if bottleneck:
        stage = bottleneck-1
        weights = [.35, .15, .15, .10]
        weights[stage] += .25
    return dict(iteration=iteration, level=level, no_best_improvement_for=iteration-row['best_at'],
                best_rate=row['best_rate'], current_rate=rate, losses=losses,
                bottleneck=['initialization','push','insert','lift','hold'][bottleneck],
                reset_stage_weights=weights, review_number=row['reviews'],
                action='review approach planner; PPO reset weights unchanged' if weights is None
                else 'increase resets at the measured bottleneck; preserve full-chain starts',
                scope='development-only adjustment; validate at the next evaluation')
