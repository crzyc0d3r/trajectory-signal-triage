"""Three ways to pick 100 trajectories out of thousands for review."""

from __future__ import annotations

import random

from signals import score
from trajectories import Trajectory


def random_sample(trajs: list[Trajectory], k: int, seed: int = 0) -> list[Trajectory]:
    rng = random.Random(seed)
    return rng.sample(trajs, k)


def length_sample(trajs: list[Trajectory], k: int) -> list[Trajectory]:
    """Heuristic: longer conversations are assumed more complex."""
    def n_user_turns(t: Trajectory) -> int:
        return sum(1 for turn in t.turns if turn.role == "user")
    return sorted(trajs, key=lambda t: (n_user_turns(t), len(t.turns)),
                  reverse=True)[:k]


def signal_sample(trajs: list[Trajectory], k: int) -> list[Trajectory]:
    """Score every trajectory with deterministic behavioral signals and
    take the top-k. No LLM in the loop, cheap enough to run always-on."""
    scored = [(score(t)[0], t.traj_id, t) for t in trajs]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [t for _, _, t in scored[:k]]
