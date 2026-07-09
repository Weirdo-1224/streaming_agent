# Agent Instructions

## Project

Streaming PatrolAgent Prototype — a Python prototype for validating causal online state tracking and risk decision-making in streaming video patrol tasks.

## Cross-Session Rule: Update Plan Checkboxes

When implementing tasks from any phased plan file under `docs/superpowers/plans/`:

1. Read the plan file at the start of the session.
2. Treat the checkboxes (`- [ ]` / `- [x]`) as the single source of truth for progress.
3. As you complete each sub-task, immediately update the plan file by changing `- [ ]` to `- [x]`.
4. Do not rely solely on an internal todo list; the plan file must reflect the real state for the next session or agent.

This rule applies especially to:

- `docs/superpowers/plans/2026-07-09-streaming-patrol-prototype-stage2.md`

## General Conventions

- Keep dependencies minimal (Python 3.10+, `tabulate`, `pytest`).
- Do not access real video, LLM APIs, databases, backends, or frontends unless explicitly asked.
- Maintain strict streaming constraints: agents may only access `stream[0:t]` at time `t`.
- Never expose `ground_truth` to agents; only the evaluator may read it.
- Run `python run_experiment.py` and `pytest` after non-trivial changes.
