# Streaming Patrol Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete Python prototype described in `docs/design.md`.

**Architecture:** The project uses a strict streaming environment that exposes only the current and past observations through methods, rule-based agents that interact with that environment, and an evaluator that is the only component allowed to read ground truth. Data is stored as JSON episodes and experiments run from `run_experiment.py`.

**Tech Stack:** Python 3.10+, standard library, `tabulate` for output tables, and `pytest` for tests.

---

### Task 1: Project Skeleton and Episode Data

**Files:**
- Create: `README.md`
- Create: `requirements.txt`
- Create: `data/episodes/*.json`
- Create package `src/` and subpackages.

- [ ] Create the documented directory structure.
- [ ] Add eight runnable episode JSON files covering two examples each for procedure order errors, missing steps, wrong objects, and safety rule violations.
- [ ] Keep every episode self-contained with `procedure`, `rules`, `stream`, `ground_truth`, and `tool_costs`.

### Task 2: Environment and Tools

**Files:**
- Create: `src/env/action.py`
- Create: `src/env/observation.py`
- Create: `src/env/streaming_patrol_env.py`
- Create: `src/tools/*.py`

- [ ] Implement action constants and validation.
- [ ] Implement `StreamingPatrolEnv` so `observe_current_window`, `get_recent_history`, and `step` never expose future observations or ground truth.
- [ ] Implement simple procedure, rule, history, and detector tools.

### Task 3: Agents and Memory

**Files:**
- Create: `src/agents/base_agent.py`
- Create: `src/agents/summary_agent.py`
- Create: `src/agents/stateseek_agent.py`
- Create: `src/memory/state_memory.py`

- [ ] Implement `BaseAgent` result collection.
- [ ] Implement `SummaryAgent` as an event-history baseline.
- [ ] Implement `StateSeekAgent` with structured state memory, rule checks, object checks, PPE checks, risk scoring, and explainable alarms.

### Task 4: Evaluation and Experiment Runner

**Files:**
- Create: `src/eval/evaluator.py`
- Create: `src/eval/metrics.py`
- Create: `src/utils/json_loader.py`
- Create: `src/utils/pretty_print.py`
- Create: `run_experiment.py`

- [ ] Load all episode JSON files.
- [ ] Run both agents independently per episode with fresh environments.
- [ ] Compute alarm accuracy, delay, evidence correctness, causal validity, cost, early alarm gap, and violation type correctness.
- [ ] Print per-episode and aggregate tables.

### Task 5: Tests and Verification

**Files:**
- Create: `tests/test_env_streaming_constraint.py`
- Create: `tests/test_stateseek_agent.py`
- Create: `tests/test_evaluator.py`

- [ ] Test strict no-future history access.
- [ ] Test ground truth is not returned by environment actions.
- [ ] Test StateSeekAgent catches representative violations.
- [ ] Test evaluator metrics.
- [ ] Run `python run_experiment.py` and `pytest`.

