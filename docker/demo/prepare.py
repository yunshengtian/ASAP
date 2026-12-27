"""Compute the distance fields of the selected assemblies and fetch the pretrained network once."""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)

from plan_sequence.generator.learning import LearningBasedGenerator  # noqa: E402
from plan_sequence.physics_planner import get_contact_graph  # noqa: E402
from utils.parallel import parallel_execute  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='test_assembly')
    parser.add_argument('--ids', required=True)
    parser.add_argument('--num-proc', type=int, default=3)
    args = parser.parse_args()
    assets = os.path.join(ROOT, './assets')
    with open(args.ids) as fp:
        folders = [os.path.join(assets, args.dir, line.strip()) for line in fp if line.strip()]
    # get_contact_graph(save_sdf=True) stores one .sdf per part, exactly as the planner does.
    jobs = [[assets, folder, None, 0.1, True] for folder in folders]
    for _ in parallel_execute(get_contact_graph, jobs, args.num_proc, desc='distance fields'):
        pass
    LearningBasedGenerator(assets, folders[0], save_sdf=True)
    print(f'[prepare] {len(folders)} assemblies ready')


if __name__ == '__main__':
    main()
