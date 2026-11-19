"""Compare equal-sized forward and mirrored BPTT steps on identical native fixtures."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ar5.tasks.side_move.joint.storage import atomic_json
from ar5.tasks.side_move.joint.supermimic.contact_comparison import compare_trials, select_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--tags', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261119)
    args = parser.parse_args()
    report = compare_trials(args.trials, args.tags, args.seed)
    if report['baseline']['fold'] == 'policy_validation':
        report['selected'] = select_validation(report)
    atomic_json(args.output, report)


if __name__ == '__main__':
    main()
