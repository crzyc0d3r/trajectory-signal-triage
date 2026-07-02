# trajectory-signal-triage

You have thousands of agent trajectories from production and an
annotation budget of 100. Which 100 do you review to actually improve
the agent — **without** spending LLM tokens to score them?

This repo implements and compares three answers on a synthetic but
realistically-shaped trajectory corpus:

1. **Random sampling** — hits the base rate; most of the budget lands
   on routine successes.
2. **Length heuristic** — "10+ messages means complexity". Surfaces
   outright breakdowns (which are long), but long conversations are
   often just multi-item routine requests, and the subtle issues hide
   in short successful runs.
3. **Signal-based sampling** — compute lightweight behavioral signals
   directly from the trajectory with deterministic rules, score each
   trajectory, and review the top scorers.

The signal groups:

| Group | Signals | How detected |
| --- | --- | --- |
| Interaction | rephrase, correction, stagnation, disengagement, satisfaction | normalized phrase matching + `difflib` sequence similarity |
| Execution | failed tool calls, identical/drifting repeated calls | rules over the execution log |
| Environment | rate limits, context overflow, upstream 5xx | phrase matching; **weight 0** in the review score (system noise, not agent decisions) |

The whole scorer is rule-based, so it can run always-on in a production
pipeline with zero LLM overhead. The generator also plants *invisible*
issues (a policy slip with no textual trace) so the detectors are
measurably imperfect — as they are in real life.

## Code map

| File | What it does |
| --- | --- |
| `trajectories.py` | Synthesizes trajectories with a controlled mix of planted issues and a ground-truth `informative` flag |
| `signals.py` | Deterministic detectors for the three signal groups + weighted scoring |
| `samplers.py` | `random_sample`, `length_sample`, `signal_sample` |
| `main.py` | Runs all three under the same budget and reports informativeness rate and subtle-issue hit rate |

## Pipeline

```mermaid
flowchart LR
    G[Production log<br/>2000 trajectories] --> S[signals.py<br/>rule-based scoring]
    G --> R[random sample]
    G --> L[length heuristic]
    S --> T[top-100 by signal score]
    R --> M[compare informativeness<br/>against ground truth]
    L --> M
    T --> M
```

## Run it

```bash
python main.py --n 2000 --budget 100 --seed 11
```

Standard library only. Expected ordering of the informativeness column:
`random < length heuristic < signal-based`, with signal-based also
finding far more *subtle* issues (problems inside technically-successful
conversations) than either baseline. Exact percentages depend on the
synthetic mix and seed.

## Notes

The approach follows a published line of work on informative-trajectory
selection for agent improvement, in which signal-based sampling beat
random and length-based selection on tau-bench-style evaluations and
now ships inside an open-source AI-native proxy. The implementation
here is original and self-contained.
