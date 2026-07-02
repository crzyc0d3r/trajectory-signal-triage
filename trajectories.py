"""Synthetic agent trajectories with planted behavioral issues.

A trajectory is a list of turns (user / agent / tool). The generator
produces mostly-clean routine conversations plus a controlled mix of
planted issues. Each trajectory carries a ground-truth ``informative``
flag: True when reviewing it would actually teach you something about
the agent (failures, subtle policy issues, inefficiency), False for
clean routine runs and pure infrastructure noise.

Design choices mirror what production data looks like:
- outright failures tend to produce LONG conversations,
- long conversations are NOT automatically interesting (multi-item
  routine requests are long and boring),
- subtle issues (redundant tool use, skipped policy steps) hide in
  short conversations where the task technically succeeded,
- environment errors (rate limits, overflow) are system noise rather
  than agent mistakes, so they are marked non-informative,
- some real issues leave no textual trace at all, so no deterministic
  detector can be perfect.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Turn:
    role: str                       # "user" | "agent" | "tool"
    text: str
    tool_name: str | None = None
    tool_args: dict | None = None
    tool_ok: bool = True


@dataclass
class Trajectory:
    traj_id: int
    turns: list[Turn] = field(default_factory=list)
    planted: list[str] = field(default_factory=list)   # ground-truth issue tags
    informative: bool = False


REQUESTS = [
    "I need to update the shipping address on order {n}.",
    "Can you check the status of ticket {n}?",
    "Please cancel my subscription number {n}.",
    "What is the balance on account {n}?",
    "Book a meeting room for project {n} tomorrow.",
]

REPHRASES = [
    "Hmm, let me put that differently: I want the delivery address changed for order {n}.",
    "Actually, what I meant was the status of support case {n}, not the invoice.",
    "Sorry, to be clear, I mean membership plan {n} should be terminated.",
]

CORRECTIONS = [
    "No, that's wrong, I asked about {n}, not something else.",
    "That's not what I asked for. Please redo it for {n}.",
]

AGENT_ACK = "Sure, let me handle that for you."
AGENT_DONE = "Done. The requested change for {n} is complete."
AGENT_BOILER = "Anything else I can help you with today?"
AGENT_CONFIRM = "Could you confirm the record number for me?"
SATISFIED = ["Thanks, that worked perfectly!", "Great, thank you, all set."]
ENV_ERRORS = ["ERROR: rate limit exceeded (429)", "ERROR: context window overflow",
              "ERROR: upstream API returned 503"]


def _tool(n: int, ok: bool = True, drift: int = 0) -> Turn:
    args = {"record_id": n + drift, "verbose": False}
    return Turn(role="tool", text="ok" if ok else "ERROR: no rows updated",
                tool_name="crm_update", tool_args=args, tool_ok=ok)


def make_trajectory(traj_id: int, rng: random.Random) -> Trajectory:
    n = rng.randint(1000, 9999)
    req = rng.choice(REQUESTS).format(n=n)
    t = Trajectory(traj_id=traj_id)
    turns = t.turns
    roll = rng.random()

    if roll < 0.36:
        # Clean routine run: request, tool call, confirmation. 5 turns.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK), _tool(n),
                  Turn("agent", AGENT_DONE.format(n=n)),
                  Turn("user", rng.choice(SATISFIED))]

    elif roll < 0.48:
        # Chatty-but-fine: the user batches 2-3 routine requests. Long
        # conversation, nothing to learn. Defeats length heuristics.
        items = rng.randint(2, 3)
        turns.append(Turn("user", req))
        for _ in range(items):
            turns += [Turn("agent", AGENT_ACK), _tool(rng.randint(1000, 9999)),
                      Turn("agent", AGENT_BOILER)]
            turns.append(Turn("user", rng.choice(REQUESTS).format(
                n=rng.randint(1000, 9999))))
        turns[-1] = Turn("user", rng.choice(SATISFIED))
        t.planted.append("chatty_clean")

    elif roll < 0.56:
        # Environment noise on an otherwise clean run: diagnostic only.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK),
                  Turn("tool", rng.choice(ENV_ERRORS), tool_name="crm_update",
                       tool_args={"record_id": n}, tool_ok=False),
                  _tool(n), Turn("agent", AGENT_DONE.format(n=n)),
                  Turn("user", rng.choice(SATISFIED))]
        t.planted.append("env_error")

    elif roll < 0.62:
        # Invisible policy slip: the agent succeeded but skipped a
        # mandatory verification step. Nothing in the text betrays it,
        # so NO deterministic signal can fire. Keeps detectors honest.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK),
                  Turn("tool", "ok", tool_name="crm_update",
                       tool_args={"record_id": n, "skip_checks": True}),
                  Turn("agent", AGENT_DONE.format(n=n)),
                  Turn("user", rng.choice(SATISFIED))]
        t.planted.append("policy_slip")
        t.informative = True

    elif roll < 0.79:
        # Subtle inefficiency: task succeeds but the agent burns
        # redundant identical tool calls first. Short conversation.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK),
                  _tool(n), _tool(n), _tool(n),
                  Turn("agent", AGENT_DONE.format(n=n)),
                  Turn("user", rng.choice(SATISFIED))]
        t.planted.append("tool_loop")
        t.informative = True

    elif roll < 0.96:
        # Subtle misalignment: the user has to rephrase once.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK),
                  Turn("agent", "I have pulled up the invoice records."),
                  Turn("user", rng.choice(REPHRASES).format(n=n)),
                  _tool(n), Turn("agent", AGENT_DONE.format(n=n)),
                  Turn("user", rng.choice(SATISFIED))]
        t.planted.append("rephrase")
        t.informative = True

    elif roll < 0.98:
        # Stagnation: the agent loops on the same clarifying question
        # until the user snaps. Eventually succeeds. Medium-long.
        turns.append(Turn("user", req))
        for _ in range(rng.randint(3, 4)):
            turns += [Turn("agent", AGENT_CONFIRM),
                      Turn("user", f"It is {n}, as I said.")]
        turns += [Turn("user", rng.choice(CORRECTIONS).format(n=n)),
                  _tool(n), Turn("agent", AGENT_DONE.format(n=n))]
        t.planted.extend(["stagnation", "correction"])
        t.informative = True

    else:
        # Outright failure: failing / drifting tool calls pile up and
        # the user abandons. Long conversation.
        turns += [Turn("user", req), Turn("agent", AGENT_ACK)]
        for k in range(rng.randint(4, 7)):
            turns += [_tool(n, ok=False, drift=k),
                      Turn("agent", "Let me try that again.")]
        turns.append(Turn("user", "This is going nowhere."))
        t.planted.extend(["tool_failure", "tool_loop", "abandonment"])
        t.informative = True

    return t


def make_dataset(n: int, seed: int = 11) -> list[Trajectory]:
    rng = random.Random(seed)
    return [make_trajectory(i, rng) for i in range(n)]
