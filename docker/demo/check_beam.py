"""Check the outputs of the beam assembly example: plan statistics and generated result files."""
import argparse
import json
import os
import sys

from PIL import Image

N_PARTS = 5
MAX_GRIPPER = 2


def check_plan(log_dir):
    with open(os.path.join(log_dir, 'stats.json')) as fp:
        stats = json.load(fp)
    print(f'[check_beam] {log_dir}: {stats}')
    return bool(stats['success']) and len(stats['sequence']) == N_PARTS - 1 and stats['n_gripper'] <= MAX_GRIPPER


def check_results(result_dir):
    ok = True
    for name in ('mesh', 'part_fix', 'path', 'pose', 'record'):
        count = len(os.listdir(os.path.join(result_dir, name)))
        expected = N_PARTS if name == 'mesh' else N_PARTS - 1
        ok = ok and count == expected
        print(f'[check_beam] {name}: {count} entries, expected {expected}')
    for gif in sorted(os.listdir(os.path.join(result_dir, 'record'))):
        with Image.open(os.path.join(result_dir, 'record', gif)) as image:
            frames = image.n_frames
            colours = len(image.convert('RGB').getcolors(maxcolors=1 << 24))
        ok = ok and frames > 10 and colours > 10
        print(f'[check_beam] {gif}: {frames} frames, {colours} colours in the first frame')
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-dir', nargs='+', required=True)
    parser.add_argument('--result-dir', required=True)
    args = parser.parse_args()
    ok = all([check_plan(path) for path in args.log_dir])
    ok = check_results(args.result_dir) and ok
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
