---
venue: ICRA
year: 2024
repo: yunshengtian__ASAP
url: https://github.com/yunshengtian/ASAP
commit: 3727e71
paper: "ASAP: Automated Sequence Planning for Complex Robotic Assembly with Physical Feasibility"
languages: C++, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/suggested_fixes.patch, docker/demo/ (run_demo.sh, sim_test.py, check_beam.py, benchmark.sh, select_assemblies.py, prepare.py, cached_batch.py, score.py)
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: "bundled beam assembly; downloaded authors' test set (240 assemblies, 124 MB) and pretrained network (20 MB)"
demo: README simulation test, then the README beam assembly planned with the heuristic and with the pretrained network, with rendered results
run_command: docker build -t asap . && docker run --rm asap
result: partial
result_detail: "Demo PASS; Table I low budget on 19 test assemblies (5-20 parts): criterion FAIL (6 of 9 cells, 5 smallest assemblies cut off by the 3 h limit); with those finished afterwards (18 of 19) heuristics 42/63/84 %, learning 47/63/74 %, random 16/21/32 % for 2/3/4 grippers (paper, all 240: 51/61/69, 55/63/70, 15/25/41)"
fixes: "git added for the libigl/Eigen download; 8 compile jobs reduced to 3 in the image; Xvfb and software OpenGL for the viewer; random baseline repaired in a wrapper (TypeError plan_grasp); repeated simulations reused in a wrapper"
image_size: 2.4 GB
build_minutes: 10
work_minutes: 360 (about 5 h of runs)
date: "2026-12-26"
---

## Summary

ASAP builds, plans and renders without a GPU or display. The README's simulation test and beam assembly work, and the authors' pretrained network is still online, so the "Learning" planner was run as inference (nothing was trained).

For Table I, the low-budget half (50 evaluations) was run on 19 of the 240 test assemblies, chosen by a rule fixed beforehand among those with at most 20 parts. **The criterion written before the run gave FAIL**: the 3 h limit cut off the five smallest assemblies, because the script ran the largest first, and the criterion counts unfinished runs as not solved. These runs were finished afterwards, except one assembly that ran out of memory. The completed table agrees with the paper within the wide spread of 19 samples: ASAP solves two to three times as many assemblies as random permutation, and more grippers help. The supplement does not replace the FAIL.

The result is partial: 19 smaller assemblies, half of the table, one seed, and a failed criterion.

## Repository

- `simulation/`: RedMax rigid-body simulator (C++), Python module `redmax_py`, OpenGL viewer.
- `plan_sequence/`: tree search (`planner/`), part selection (`generator/`), feasibility checks, batch scripts.
- `plan_robot/`: grasp and arm planning (not used in Table I, not run here).
- Weights: `plan_sequence/generator/learning.py` downloads `pretrained_model.pt` at first use.
- One branch, no releases. All issues were read; the installation problems there (issues 1, 15, 22, 23) come from newer CMake/Eigen/GCC or torch-sparse. None appeared with Debian 12, Python 3.8 and the versions of `environment.yml`.

## Steps

1. **Image.** Python 3.8 and the versions of `environment.yml`, CPU builds of torch 1.13.1, torch-scatter and torch-sparse. First build error: `could not find git for clone of eigen-populate` (libigl downloads Eigen); `git` added. `simulation/setup.py` has `-j8` fixed; it is changed to `-j3` in the image only.
2. **Demo, first run: FAIL in my own check.** After the README's 2000 steps the upper box was at 6.099 cm, expected 6.0 ± 0.05. A trace showed that the boxes still bounce at 2000 steps and rest at 1.997 and 5.987 cm from about 3500. The check now measures at 5000 steps; the tolerance is unchanged.
3. **Timing pilot** on six other assemblies. One evaluation takes about 15-40 s, mostly the stability simulation. Assemblies above 20 parts did not fit in the time (paper: median 1705 s for 21-30 parts, 4190 s above 30, per run).
4. **Wrapper `docker/demo/cached_batch.py`** around the authors' `run_seq_plan_batch.py`:
   - reuses the result of a feasibility check already made in the same process (heuristics and network, 2/3/4 grippers);
   - does not build `ConnectPathPlanner`, whose only use is commented out in `physics_planner.py` (`plan_path`);
   - ends a depth-first run when the budget cannot be met any more (k parts left need at least k - 2 evaluations).

   Check against the unmodified authors' script: 5 runs (03454 and 06681 with 2 and 3 grippers, 00433 with 2) gave the same success, sequence, grippers and number of evaluations. None of these used the early end of the third point; for that there is one comparison, the pilot assembly 01235: not solved after 51 evaluations without it, ended after 44 with it.
5. **Random baseline.** `randseq` stops as released with `TypeError: plan() got an unexpected keyword argument 'plan_grasp'`: `run_seq_plan.py` passes the grasp options to every planner, but `RandomSequencePlanner.plan()` does not accept them. The wrapper drops these options.
6. **Criterion** written at 18:28:58, before the first scoring run (18:29), and not changed. Assemblies sorted by (parts, id), every 8th from index 4, at most 20 parts: 19 assemblies. Table I gives rates for all 240 only; if larger assemblies are not easier, the rate S of the paper bounds the rate of the 151 assemblies with at most 20 parts to S ... S x 240/151. PASS needs: (A) at least 8 of 9 cells whose 95 % Clopper-Pearson interval overlaps this range; (B) both ASAP variants at least 15 points above random with 2 and 3 grippers, and above it with 4; (C) 4 grippers not worse than 2. Unfinished runs count as not solved.
7. **Scoring run**, 3 h limit: FAIL (A: 6 of 9; B and C true).
8. **Supplement**: the seven assemblies with missing runs were completed separately. 04730 (8 parts) was killed at the 24 GB memory limit after 39 min and stays not solved.

## Result

Settings: DFS, `--budget 50 --early-term --timeout 7200`, seed 0, other options at the repository's defaults (3 poses, no pose reuse). "N parts held" of the paper = `--max-gripper N`.

| Method | Grippers | Paper, 240 assemblies (%) | Range for up to 20 parts (%) | Scoring run (criterion) | Completed afterwards |
| --- | --- | --- | --- | --- | --- |
| ASAP heuristics | 2 | 51.25 | 51.2 - 81.5 | 5/19 = 26.3 % (outside) | 8/19 = 42.1 % |
| ASAP heuristics | 3 | 61.25 | 61.2 - 97.4 | 8/19 = 42.1 % | 12/19 = 63.2 % |
| ASAP heuristics | 4 | 68.75 | 68.8 - 100 | 12/19 = 63.2 % | 16/19 = 84.2 % |
| ASAP learning | 2 | 54.58 | 54.6 - 86.7 | 6/19 = 31.6 % | 9/19 = 47.4 % |
| ASAP learning | 3 | 62.92 | 62.9 - 100 | 8/19 = 42.1 % | 12/19 = 63.2 % |
| ASAP learning | 4 | 69.58 | 69.6 - 100 | 10/19 = 52.6 % | 14/19 = 73.7 % |
| Random permutation | 2 | 14.58 | 14.6 - 23.2 | 0/19 = 0 % | 3/19 = 15.8 % |
| Random permutation | 3 | 25.42 | 25.4 - 40.4 | 0/19 = 0 % (outside) | 4/19 = 21.1 % |
| Random permutation | 4 | 41.25 | 41.2 - 65.6 | 1/19 = 5.3 % (outside) | 6/19 = 31.6 % |

In the scoring run 5 assemblies were missing for ASAP and 6-7 for random. In the completed table only 04730 is missing (without it: heuristics 8, 12, 16 of 18). The completed table would meet A (9 of 9), B and C, but it was made after the FAIL was known.

```
[score] A: 6 of 9 cells compatible (at least 8): False
[score] B: points above random [26.3, 42.1, 57.9, 31.6, 42.1, 47.4]: True
[score] C: 4 grippers not worse than 2: True
[benchmark] RESULT: FAIL
```

Median time of one ASAP run on its own (shared computer, indicative): 50 s for 5 parts, 188 s for 6-10, 378 s for 11-20; paper 43, 97 and 431 s. The longest run took 2236 s, so the 2 h limit of the paper never acted.

Demo:

```
[demo] 1/5 simulation test (box_stack, 2000 steps)
[sim_test] box1: height 1.9968 cm, expected 2.0 cm -> ok
[sim_test] mesh1: height 5.9867 cm, expected 6.0 cm -> ok
[demo] 2/5 beam assembly: DFS + outside-in heuristic
[seq_plan] stats: {'success': True, 'n_eval': 3, 'n_gripper': 1, 'sequence': ['1', '0', '3', '2'], 'time': 52.67, 'total_n_eval': 3, 'stop_msg': 'solution found'}
[demo] 3/5 beam assembly: DFS + pretrained network
[seq_plan] stats: {'success': True, 'n_eval': 4, 'n_gripper': 1, 'sequence': ['0', '1', '3', '2'], 'time': 57.03, 'total_n_eval': 4, 'stop_msg': 'solution found'}
[demo] 4/5 beam assembly: result generation with rendered GIFs
[demo] 5/5 check of the outputs
[check_beam] 0_1.gif: 11 frames, 245 colours in the first frame
[check_beam] 1_0.gif: 11 frames, 251 colours in the first frame
[check_beam] 2_3.gif: 11 frames, 253 colours in the first frame
[check_beam] 3_2.gif: 11 frames, 248 colours in the first frame
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/yunshengtian__ASAP.git
cd yunshengtian__ASAP
docker build -t asap .
docker run --rm --cpus=3 --memory=24g asap                 # demo, about 5 minutes

# Table I subset (about 4 hours on 3 cores)
mkdir -p <data> <out>
curl -L -o <data>/test_assembly.zip https://people.csail.mit.edu/yunsheng/ASAP/dataset_2404/test_assembly.zip
unzip -q <data>/test_assembly.zip -d <data>
chmod -R a+rwX <data>/test_assembly <out>                  # the container runs as user 1000
docker run --rm --cpus=3 --memory=24g -v <data>/test_assembly:/asap/assets/test_assembly \
    -v <out>:/out asap bash docker/demo/benchmark.sh
```

`LIMIT` is 6 h in this script; `-e LIMIT=10800` is the limit of the scoring run. The script of the scoring run started with the largest assemblies. This one starts with the smallest, so a time limit cuts the largest ones.

## Limitations / notes

- 19 assemblies give a spread of about ±22 points for each cell: the comparison can show large differences (ASAP against random), not the 1-3 points between Learning and Heuristics.
- Not run: the high budget (400 evaluations), assemblies above 20 parts, Genetic Algorithm (not in the repository), Assemble Them All (another repository), Table II, grasp and arm planning.
- **"Parts held".** `--max-gripper N` counts the gripper that moves the part, so at most N - 1 parts are held. If the paper means N parts held besides the moved one, its columns would be `--max-gripper` 3, 4 and 5. Algorithm 2 of the paper counts the parts held in the remaining assembly (`|Pg| <= M`), which speaks for the second reading. The completed numbers fit both, so this is open.
- **`--early-term` can lose a solution.** The search stops at the first two-part leaf, and the separation of these two parts is only checked afterwards. For 00437 that check fails and the heuristic run counts as a failure; without `--early-term` it is solved at evaluation 39 (2 grippers) and 37 (3 and 4). In Algorithm 1 of the paper the search returns only when one part is left. Did the runs of Table I use the option? Not known.
- **Memory leak in the simulator.** `Simulation::~Simulation()` is empty and nothing else frees the robot, bodies and distance fields. Creating and deleting the same simulation six times adds about 265 MB each time for 04730 and 12.5 MB for 03576. This explains the 24 GB of 04730. The paper used 4 GB per core; whether runs there also ended this way is not known.
- One path simulation stops after 60 s of wall-clock time (`MAX_TIME`), so a busy computer can change results. In a few runs one check of six directions took more than 60 s in total (`slow_paths` in `stats.json`); whether a single direction reached the limit was not recorded.
- The network samples its point clouds before the seed is set, so the Learning rows can vary between runs.
- The README command for `assets/subdivide_batch.py` lacks the required `--max-edge`. It was not needed: the meshes sampled from the test set already have edges up to 0.5.

## Reviewer note (2026-12-26)

- The solved counts of both rounds were computed again from the `stats.json` files with separate code: same values as in the table.
- `RandomSequencePlanner.plan()` lacks the grasp arguments that `run_seq_plan.py` passes, and `Simulation::~Simulation()` is empty: both confirmed in the source.
- The order of the runs (largest assemblies first, so that the time limit cut the smallest) was our mistake, not a fault of ASAP. The FAIL of the
  criterion therefore says little about the method, but it stands.
- The result stays **partial**.

## Test of this branch

Tests of 26 and 27 December 2026 on the same shared computer, 2 cores, 24 GB of memory. The files of `docker/suggested_fixes.patch` are not applied in the image of this branch; they were tested in a second image.

**Image and scripts**, built from a fresh clone of the branch:

- `docker run --rm asap`: PASS, with the same sequences and numbers of evaluations as above.
- `benchmark.sh` now starts with the smallest assemblies. Tested with two processes and `LIMIT=1500` (25 minutes): the order was 03454, 02329, 02628, 06681, 04730 (5, 6, 7, 7, 8 parts), and the limit cut the larger ones. It finished 33 runs, and all have the same success, sequence, grippers and number of evaluations as the runs of the table. With 15 of 19 assemblies missing (16 for random), this short test ends with `RESULT: FAIL`, as it must. The complete benchmark was not repeated.

**The changes of `docker/suggested_fixes.patch`**, with the authors' own scripts (not the wrapper):

1. *Random planner.* As released, `run_seq_plan.py` and `run_seq_plan_batch.py` stop with the TypeError. With the grasp arguments added to `plan()`, 03454 with 2 grippers gives the same result as with the wrapper (30 evaluations, sequence 0, 5, 3, 1). Together with `--base-part`, this planner still stops with a `ValueError`, because it also tries to remove the base part. This is not needed for Table I.
2. *Memory.* `Simulation` creates the robot and the bodies, nothing else keeps them, and the Python bindings do not return pointers to them. The change makes `~Body()` virtual and deletes the bodies in `~Simulation()`, after the viewer. Joints, forces and the robot object are still not deleted; they are small.

   | Memory of the process (MB) | released | with the change |
   | --- | --- | --- |
   | 04730 (8 parts), after creating and deleting one simulation 1 / 6 times | 371 / 1693 | 143 / 134 (¹) |
   | 04730, then six path checks and three stability checks | 5571 | 665 |
   | 03576 (19 parts), after 1 / 6 times | 312 / 367 | 137 / 142 |
   | 03576, then the same checks | 569 | 143 |

   (¹) in one process after the other two assemblies; it started at 143 MB. The released version started at 105 MB for 04730 and at 303 MB for 03576.

   The paths, the final states and the stability results of these checks are identical to the last bit (beam assembly, 03576 and 04730; stability checks of 200 steps). No crash with 50 simulations deleted in mixed order, with options objects that outlive their simulation, and with two simulations that were shown in the viewer.
3. *`--early-term`.* The last two parts are checked as soon as they are reached, and the search goes on if they do not come apart. 00437 with 2 grippers is then solved at evaluation 39, with the same sequence as without `--early-term`. The beam assembly, 03454 and 06681 (2 and 3 grippers) give the same results as before. The random planner has its own copy of this code, which was not changed.

The run of 04730 that had been killed at 24 GB after 39 minutes was repeated with the patch: the container stayed below 0.9 GB for 41 minutes. It was then stopped, before the first of its six configurations had finished, so 04730 still has no result.

`redmax_py.make_sim()`, the examples built in C++, crashes as released for all eight names (segmentation fault: the bodies are initialised before the robot is given to the simulation). ASAP does not use it, and the change above makes no difference to it.
