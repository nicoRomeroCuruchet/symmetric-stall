"""paper_fig_policy_heatmaps.py — Fig: the converged policy and value function.

The 3 x 3 figure of the policy subsection: commanded elevator, commanded
throttle and minimum altitude loss over the (alpha, gamma) plane at q = 0,
one row per airspeed, with the switching boundary traced in white and its
mean angle of attack dashed. The drawing lives in train.plot_heatmaps; this
is the entry point that gives it the policy of the run configuration and an
output directory, so the figure is regenerated like every other one.

Output: riley_symmetric_stall_heatmaps.png in paths.out_dir(), the name the
manuscript reads.

    PYTHONPATH=src THRUST_MODEL=riley STALL_POLICY=<npz> STALL_OUT=<dir> \\
        python scripts/paper1/paper_fig_policy_heatmaps.py
"""
import logging
import os

logger = logging.getLogger(__name__)


def main():
    os.environ.setdefault("THRUST_MODEL", "riley")
    from symmetric_stall import paths, train
    from symmetric_stall.aircraft.symmetric_stall import SymmetricStall

    pi = paths.load_policy(env=SymmetricStall())
    paths.ensure_states_space(pi)
    # An absolute prefix makes plot_heatmaps write outside its own results/.
    prefix = str(paths.out_dir().resolve() / "riley_symmetric_stall")
    train.plot_heatmaps(pi, prefix, boundary=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
