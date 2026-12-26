"""Success rates of a benchmark run beside Table I of the paper (low budget), and the pass criterion."""
import argparse
import json
import os
import sys

from scipy.stats import beta

METHODS = {
    'dfs-heur-out': ('ASAP heuristics', (51.25, 61.25, 68.75)),
    'dfs-learn': ('ASAP learning', (54.58, 62.92, 69.58)),
    'randseq-rand': ('Random permutation', (14.58, 25.42, 41.25)),
}
GRIPPERS = (2, 3, 4)
TEST_SET, SMALL_SET = 240, 151  # assemblies in the test set, and with at most 20 parts
BUDGET = 50


def interval(k, n):
    low = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return 100 * low, 100 * high


def solved(path):
    if not os.path.exists(path):
        return None
    with open(path) as fp:
        stats = json.load(fp)
    return bool(stats['success']) and stats['n_eval'] <= BUDGET


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    with open(os.path.join(args.out_dir, 'ids.txt')) as fp:
        ids = [line.strip() for line in fp if line.strip()]
    rates, compatible = {}, 0
    print(f'{"method":20s} grippers  solved  rate %  95 % interval   paper, all 240  range for <= 20 parts')
    for method, (label, paper) in METHODS.items():
        for gripper, value in zip(GRIPPERS, paper):
            results = [solved(os.path.join(args.out_dir, 'logs', f'g{gripper}', method, 's0', name, 'stats.json')) for name in ids]
            count, missing = sum(bool(x) for x in results), results.count(None)
            low, high = interval(count, len(ids))
            top = min(100.0, value * TEST_SET / SMALL_SET)
            good = low <= top and high >= value
            compatible += good
            rates[method, gripper] = 100 * count / len(ids)
            print(f'{label:20s} {gripper:8d}  {count:3d}/{len(ids)}  {rates[method, gripper]:6.1f}  {low:5.1f} - {high:5.1f}   {value:14.2f}  '
                  f'{value:5.1f} - {top:5.1f} {"ok" if good else "OUTSIDE"}{f" ({missing} missing)" if missing else ""}')
    margins = {(m, g): rates[m, g] - rates['randseq-rand', g] for m in list(METHODS)[:2] for g in GRIPPERS}
    check_a = compatible >= 8
    check_b = all(value >= 15 if gripper < 4 else value > 0 for (_, gripper), value in margins.items())
    check_c = all(rates[m, 4] >= rates[m, 2] for m in METHODS)
    print(f'[score] A: {compatible} of 9 cells compatible (at least 8): {check_a}')
    print(f'[score] B: points above random {[round(v, 1) for v in margins.values()]}: {check_b}')
    print(f'[score] C: 4 grippers not worse than 2: {check_c}')
    passed = check_a and check_b and check_c
    print(f'[benchmark] RESULT: {"PASS" if passed else "FAIL"}')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
