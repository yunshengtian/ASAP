"""Run the README simulation test (test_sim/test_simple_sim.py, box_stack) without a user.

The upstream script opens a viewer that replays the motion until the window is closed. Here the
replay is played once. After the 2000 steps of the README (2 s) the boxes still move a little, so
the simulation goes on to 5000 steps before the heights are checked: both boxes have 4 cm edges and
must come to rest with their centres at 2 cm and 6 cm above the ground.
"""
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, ROOT)

from utils.renderer import SimRenderer  # noqa: E402

EXPECTED = {'box1': 2.0, 'mesh1': 6.0}
TOLERANCE = 0.05
SETTLE_STEPS = 3000
heights = {}


def replay_once(sim, record=False, record_path=None, make_video=False):
    sim.viewer_options.loop = False
    sim.viewer_options.infinite = False
    sim.viewer_options.speed = 5.0
    sim.replay()
    sim.forward(SETTLE_STEPS, verbose=False, test_derivatives=False)
    for name in EXPECTED:
        heights[name] = float(sim.get_joint_qm(name)[2])


def main():
    SimRenderer.replay = staticmethod(replay_once)
    script = os.path.join(ROOT, 'test_sim', 'test_simple_sim.py')
    sys.argv = [script, '--model', 'box/box_stack', '--steps', '2000']
    runpy.run_path(script, run_name='__main__')
    ok = bool(heights)
    for name, value in heights.items():
        good = abs(value - EXPECTED[name]) <= TOLERANCE
        ok = ok and good
        print(f'[sim_test] {name}: height {value:.4f} cm, expected {EXPECTED[name]:.1f} cm -> {"ok" if good else "WRONG"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
