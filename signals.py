"""Deterministic behavioral signals computed from trajectory data.

No LLM anywhere: everything is normalized phrase matching, sequence
similarity, and simple rules over execution logs. Signals fall into
three groups:

1. Interaction signals (user rephrases, corrections, agent stagnation,
   abandonment, satisfaction),
2. Execution signals (tool calls that fail, identical or drifting
   repeated calls),
3. Environment signals (rate limits, overflow, upstream errors) -
   useful for diagnosis but excluded from the review score, because
   they reflect system constraints rather than agent decisions.
"""

from __future__ import annotations

import difflib
import string

from trajectories import Trajectory, Turn

CORRECTION_PHRASES = ["that's wrong", "that's not what i asked",
                      "no, that", "please redo", "as i said"]
REPHRASE_PHRASES = ["what i meant", "let me put that differently",
                    "to be clear", "in other words"]
SATISFACTION_PHRASES = ["that worked", "thank you", "thanks", "all set", "perfect"]
ABANDON_PHRASES = ["going nowhere", "forget it", "never mind", "i give up"]
ENV_ERROR_PHRASES = ["rate limit", "context window overflow", "503", "429"]


def _norm(text: str) -> str:
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


def _contains(text: str, phrases: list[str]) -> bool:
    low = text.lower()
    return any(p in low for p in phrases)


def interaction_signals(traj: Trajectory) -> dict[str, bool]:
    users = [t for t in traj.turns if t.role == "user"]
    agents = [t for t in traj.turns if t.role == "agent"]

    # Rephrase: explicit rephrase phrasing, or two user messages that are
    # similar-but-not-identical (the user is restating the same need).
    rephrase = any(_contains(u.text, REPHRASE_PHRASES) for u in users) or any(
        0.55 <= _sim(a.text, b.text) <= 0.92 for a, b in zip(users, users[1:])
    )
    correction = any(_contains(u.text, CORRECTION_PHRASES) for u in users)
    # Stagnation: the agent repeats itself almost verbatim.
    stagnation = any(_sim(a.text, b.text) > 0.9
                     for i, a in enumerate(agents) for b in agents[i + 1:])
    # Disengagement: the conversation ends without any satisfaction cue.
    last_user = users[-1].text if users else ""
    disengaged = _contains(last_user, ABANDON_PHRASES) or (
        bool(users) and traj.turns[-1].role == "user"
        and not _contains(last_user, SATISFACTION_PHRASES)
    )
    satisfaction = any(_contains(u.text, SATISFACTION_PHRASES) for u in users)
    return {"rephrase": rephrase, "correction": correction,
            "stagnation": stagnation, "disengagement": disengaged,
            "satisfaction": satisfaction}


def execution_signals(traj: Trajectory) -> dict[str, bool]:
    calls = [t for t in traj.turns if t.role == "tool" and not _is_env_error(t)]
    failed = any(not c.tool_ok for c in calls)

    # Loop: repeated calls to the same tool with identical args, or with
    # args that drift slightly (retry storms that never change strategy).
    loop = False
    for a, b in zip(calls, calls[1:]):
        if a.tool_name != b.tool_name:
            continue
        if a.tool_args == b.tool_args:
            loop = True
        elif _sim(str(sorted((a.tool_args or {}).items())),
                  str(sorted((b.tool_args or {}).items()))) > 0.8:
            loop = True
    return {"tool_failure": failed, "tool_loop": loop}


def environment_signals(traj: Trajectory) -> dict[str, bool]:
    env = any(_is_env_error(t) for t in traj.turns if t.role == "tool")
    return {"env_error": env}


def _is_env_error(turn: Turn) -> bool:
    return _contains(turn.text, ENV_ERROR_PHRASES)


# Signal weights for review scoring. Environment signals get weight 0:
# they are reported, but they should not spend annotation budget.
WEIGHTS = {
    "rephrase": 2.0,
    "correction": 2.5,
    "stagnation": 2.0,
    "disengagement": 1.5,
    "satisfaction": -1.0,   # confirmed success lowers review priority
    "tool_failure": 2.0,
    "tool_loop": 2.0,
    "env_error": 0.0,
}


def score(traj: Trajectory) -> tuple[float, dict[str, bool]]:
    fired: dict[str, bool] = {}
    fired.update(interaction_signals(traj))
    fired.update(execution_signals(traj))
    fired.update(environment_signals(traj))
    total = sum(WEIGHTS[name] for name, on in fired.items() if on)
    return total, fired
