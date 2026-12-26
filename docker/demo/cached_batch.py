"""Run plan_sequence/run_seq_plan_batch.py without repeating identical simulations.

Table I needs the same assembly with several part generators and gripper numbers, and these runs
repeat many feasibility checks. Both checks are deterministic functions of their arguments, so
their results are remembered within this process (use --num-proc 1). In addition, the
ConnectPathPlanner object is not built: the planner creates it for every check, but the only call
that uses it is commented out in MultiPartPathPlanner.plan_path. Neither changes a result.
A depth-first run also ends as soon as the budget cannot be met any more: every evaluation removes
at most one part, so a node with k parts needs at least k - 2 further evaluations. Such a run is a
failure for this budget in any case (stop_msg "budget out of reach").
The seconds saved are added to stats.json ("time_reused"), so time + time_reused is the time of a
run on its own. Not for --plan-grasp / --plan-arm (the paths are not kept).

The random baseline ("randseq") stops with a TypeError as released: run_seq_plan.py passes the
grasp options to every planner, but RandomSequencePlanner.plan() does not accept them. They are
dropped here (it has no grasp planning).
"""
import os
import runpy
import sys
from time import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)

from plan_sequence import feasibility_check, physics_planner  # noqa: E402
from plan_sequence.planner import base, dfs, random as random_planner  # noqa: E402

REUSE = os.environ.get('NO_REUSE') is None
original_assemblable = base.check_assemblable
original_stable = feasibility_check.check_stable
original_log = base.SequencePlanner.log
original_dfs_plan = dfs.DFSSequencePlanner.plan
original_dfs_update = dfs.DFSSequencePlanner._update_tree
original_seed = base.SequencePlanner.seed
original_random_plan = random_planner.RandomSequencePlanner.plan
GRASP_OPTIONS = ('plan_grasp', 'plan_arm', 'gripper_type', 'gripper_scale', 'optimizer')
memory = {}
counter = {'reused': 0.0, 'slow_paths': 0}


def pose_key(pose):
    return None if pose is None else np.asarray(pose).tobytes()


def remember(key, function):
    if REUSE and key in memory:
        result, seconds, slow = memory[key]
        counter['reused'] += seconds
    else:
        start = time()
        result = function()
        seconds = time() - start
        slow = seconds > physics_planner.MAX_TIME
        memory[key] = (result, seconds, slow)
    counter['slow_paths'] += int(slow and key[0] == 'path')
    return result


def check_assemblable(asset_folder, assembly_dir, parts_fix, part_move, pose=None, **kwargs):
    key = ('path', assembly_dir, tuple(parts_fix), part_move, pose_key(pose))
    action = remember(key, lambda: original_assemblable(
        asset_folder, assembly_dir, parts_fix, part_move, pose=pose, **kwargs)[0])
    return action, None


def check_stable(asset_folder, assembly_dir, parts_fix, parts_move, pose=None, *args, **kwargs):
    key = ('stable', assembly_dir, tuple(parts_fix), tuple(parts_move), pose_key(pose))
    success, parts_fall = remember(key, lambda: original_stable(
        asset_folder, assembly_dir, parts_fix, parts_move, pose, *args, **kwargs))
    if not success and parts_fall is None:  # stopped by the time limit: not a result
        del memory[key]
    return success, None if parts_fall is None else list(parts_fall)


def seed(self, value):
    counter.update(reused=0.0, slow_paths=0)
    original_seed(self, value)


def dfs_plan(self, budget, *args, **kwargs):
    self.full_budget = budget
    self.evaluated = 0
    self.out_of_reach = False
    return original_dfs_plan(self, budget, *args, **kwargs)


def dfs_update(self, tree, parts_parent, parts_child, n_eval, sim_info):
    original_dfs_update(self, tree, parts_parent, parts_child, n_eval, sim_info)
    if self.out_of_reach:  # remaining poses of the last part
        return
    self.evaluated += 1
    if len(parts_child) == 2 and sim_info['feasible']:
        return
    if self.full_budget is not None and n_eval + len(self.G_path[-1]) - 2 > self.full_budget:
        self.out_of_reach = True
        self.n_eval = self.full_budget  # ends the loop of SequencePlanner.plan


def log(self, tree, stats, log_dir, plot=False):
    if getattr(self, 'out_of_reach', False):
        self.n_eval = self.evaluated
        self.stop_msg = 'budget out of reach'
    stats['time_reused'] = round(counter['reused'], 2)
    stats['slow_paths'] = counter['slow_paths']
    original_log(self, tree, stats, log_dir, plot)


def random_plan(self, *args, **kwargs):
    return original_random_plan(self, *args, **{k: v for k, v in kwargs.items() if k not in GRASP_OPTIONS})


def main():
    if REUSE:
        physics_planner.ConnectPathPlanner = lambda *args, **kwargs: None
    base.check_assemblable = check_assemblable
    feasibility_check.check_stable = check_stable
    base.SequencePlanner.seed = seed
    base.SequencePlanner.log = log
    if REUSE:
        dfs.DFSSequencePlanner.plan = dfs_plan
        dfs.DFSSequencePlanner._update_tree = dfs_update
    random_planner.RandomSequencePlanner.plan = random_plan
    script = os.path.join(ROOT, 'plan_sequence', 'run_seq_plan_batch.py')
    sys.argv[0] = script
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
