# Prioritizing agent trajectories for review

Given a budget of 100 human reviews, which 100 agent trajectories should
you select from thousands of runs? This project ranks candidates using
signals from the traces without spending tokens on a model judge.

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

![Prioritizing agent trajectories for review workflow from Production log to compare informativeness](docs/architecture.svg)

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
