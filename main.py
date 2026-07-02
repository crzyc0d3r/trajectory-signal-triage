"""Compare random vs length-based vs signal-based trajectory sampling.

Run:
    python main.py [--n 2000] [--budget 100] [--seed 11]
"""

from __future__ import annotations

import argparse

from samplers import length_sample, random_sample, signal_sample
from signals import score
from trajectories import Trajectory, make_dataset


def informativeness(selection: list[Trajectory]) -> float:
    return sum(t.informative for t in selection) / len(selection)


def subtle_hit_rate(selection: list[Trajectory]) -> float:
    """Among selected trajectories where the task SUCCEEDED, how many
    still carry a real (planted) issue worth reviewing? These are the
    subtle cases: policy slips, redundant tool use, extra steps."""
    succeeded = [t for t in selection if "abandonment" not in t.planted
                 and "tool_failure" not in t.planted]
    if not succeeded:
        return 0.0
    return sum(t.informative for t in succeeded) / len(succeeded)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000,
                        help="trajectories in the production log")
    parser.add_argument("--budget", type=int, default=100,
                        help="how many trajectories reviewers can read")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    trajs = make_dataset(args.n, seed=args.seed)
    base_rate = sum(t.informative for t in trajs) / len(trajs)

    methods = {
        "random sampling": random_sample(trajs, args.budget, seed=args.seed),
        "length heuristic": length_sample(trajs, args.budget),
        "signal-based": signal_sample(trajs, args.budget),
    }

    print(f"\n{args.n} production trajectories, review budget = {args.budget}")
    print(f"base rate of informative trajectories: {base_rate:.1%}\n")
    header = f"{'method':<20}{'informative in sample':>24}{'subtle issues found':>22}"
    print(header)
    print("-" * len(header))
    for name, sel in methods.items():
        print(f"{name:<20}{informativeness(sel):>23.1%}"
              f"{subtle_hit_rate(sel):>21.1%}")

    # Show what the signals actually fired on one flagged trajectory.
    top = signal_sample(trajs, 1)[0]
    total, fired = score(top)
    print(f"\nExample: trajectory #{top.traj_id} "
          f"(score {total:.1f}, planted issues: {top.planted})")
    for sig, on in fired.items():
        if on:
            print(f"  fired: {sig}")


if __name__ == "__main__":
    main()
