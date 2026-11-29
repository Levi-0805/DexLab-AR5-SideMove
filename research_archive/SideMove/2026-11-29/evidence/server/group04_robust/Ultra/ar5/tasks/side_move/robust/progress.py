"""User-directed >90% advancement and per-domain 500-update stagnation review."""

THRESHOLD = .90
STALL_UPDATES = 500


def qualifies(rate, old_drop, coverage):
    return rate > THRESHOLD and old_drop <= .05 and coverage > .90


def domain_ready(domain, level):
    report=domain['report'];count=report['counts'][str(level)]
    cells=report.get('bins_by_level',{}).get(str(level),8)
    return (count['accepted']/max(1,count['proposed']) > THRESHOLD and
            {row['bin'] for row in domain['metadata']} == set(range(cells)))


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
        focus=min(.55,.4+.1*(row['reviews']-1))
        weights=[.35]+[(.65-focus)/2]*3
        weights[stage]=focus
        if stage==0:
            focus=min(.75,.65+.05*(row['reviews']-1))
            weights=[focus]+[(1-focus)/3]*3
    changed=weights is not None and weights!=row.get('last_weights')
    row['last_weights']=weights
    return dict(iteration=iteration, level=level, no_best_improvement_for=iteration-row['best_at'],
                best_rate=row['best_rate'], current_rate=rate, losses=losses,
                bottleneck=['initialization','push','insert','lift','hold'][bottleneck],
                reset_stage_weights=weights, review_number=row['reviews'],parameter_changed=changed,
                requires_structural_review=weights is None or not changed,
                action='review approach planner; PPO reset weights unchanged' if weights is None
                else ('increase resets at the measured bottleneck; preserve full-chain starts' if changed
                      else 'sampling adjustment exhausted; trajectory/controller review required'),
                scope='development-only adjustment; validate at the next evaluation')
