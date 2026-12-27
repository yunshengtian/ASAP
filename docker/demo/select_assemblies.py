"""Write a stratified subset of the test set: sort by (number of parts, id), take every STEP-th one."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--start', type=int, required=True)
    parser.add_argument('--max-parts', type=int, default=None)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    items = []
    for name in os.listdir(args.dir):
        path = os.path.join(args.dir, name)
        if os.path.isdir(path):
            count = sum(entry.endswith('.obj') for entry in os.listdir(path))
            items.append((count, name))
    items.sort()
    chosen = items[args.start::args.step]
    if args.max_parts is not None:
        chosen = [item for item in chosen if item[0] <= args.max_parts]
    with open(args.out, 'w') as fp:
        fp.writelines(f'{name}\n' for _, name in chosen)
    print(f'[select] {len(chosen)} of {len(items)} assemblies, parts: {[count for count, _ in chosen]}')


if __name__ == '__main__':
    main()
