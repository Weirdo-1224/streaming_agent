# Streaming Patrol Prototype Stage-2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Cross-session rule:** As you complete each sub-task, immediately update this file by changing `- [ ]` to `- [x]` for the completed item. This plan file is the single source of truth for progress across conversations. Do not rely solely on an internal todo list.
>
> **Current status:** Task 1 is complete. Start from Task 2 in the next session.

**Goal:** Enhance the existing Python prototype described in `docs/design01.md`. Do not rebuild the project. Add harder episodes, a stronger RuleOnlyStreamingAgent baseline, and StateSeekAgent ablation experiments.

**Prerequisites:** Stage 1 (`docs/design.md`) is complete and `python run_experiment.py` + `pytest` pass.

**Architecture:** The strict streaming environment, rule-based agents, evaluator, and JSON episode data remain the same. New components are additive.

**Tech Stack:** Python 3.10+, standard library, `tabulate`, `pytest`.

---

### Task 1: Extend Episode Data (Harder Distribution)

**Files:**
- Add: `data/episodes/normal_no_violation_*.json` (4 files)
- Add: `data/episodes/noisy_normal_*.json` (4 files)
- Add: `data/episodes/delayed_violation_*.json` (4 files)
- Add: `data/episodes/low_confidence_ambiguous_*.json` (4 files)
- Update: `src/utils/json_loader.py`

- [x] Keep the original 8 episodes unchanged.
- [x] Add 16 new episodes so the total is at least 24.
- [x] Implement `normal_no_violation` episodes with `violation: false` and `violation_type: "none"`.
- [x] Implement `noisy_normal` episodes with harmless distractor events (`talk_with_worker`, `look_around`, `camera_shake`, `temporary_occlusion`).
- [x] Implement `delayed_violation` episodes where an ambiguous low-confidence event at `t=2` is confirmed only at `t=3`; set `earliest_valid_alarm_time` to the confirmable time.
- [x] Implement `low_confidence_ambiguous` episodes where `observed_event` is `unknown` with `possible_events`, and a later detector observation confirms the violation.
- [x] Make `json_loader.py` tolerate optional new fields: `ambiguous`, `possible_events`, `tool_hint`, `difficulty`, `expected_behavior`.
- [x] Ensure every episode contains `procedure`, `rules`, `stream`, `ground_truth`, and `tool_costs`.

---

### Task 2: Add RuleOnlyStreamingAgent Baseline

**Files:**
- Create: `src/agents/rule_only_agent.py`
- Update: `src/agents/__init__.py`
- Update: `run_experiment.py`

- [x] Implement `RuleOnlyStreamingAgent` as a rule-pipeline baseline.
- [x] Maintain `completed_steps`, `current_step`, `person_state`, `device_state`, `region_state`.
- [x] Check preconditions, PPE/region rules, and object consistency.
- [x] Alarm immediately when a violation is certain; otherwise `continue`.
- [x] Do **not** use `risk_score`, `evidence_buffer` management, active recheck, or cost-aware action selection.
- [x] On ambiguous/low-confidence observations, simply `continue`.
- [x] Output alarm format consistent with other agents, with `risk_score: None` and `agent_type: "rule_only"`.
- [x] Register the agent in `src/agents/__init__.py` and `run_experiment.py`.

---

### Task 3: Refactor StateSeekAgent for Ablation Support

**Files:**
- Update: `src/agents/stateseek_agent.py`
- Update: `src/memory/state_memory.py` (if needed)

- [x] Add constructor flags: `use_person_state`, `use_device_state`, `use_evidence_buffer`, `use_risk_score`, `use_recheck`, `use_rule_verification`.
- [x] Ensure each flag actually disables the corresponding behavior in `act()`.
- [x] Keep the full-featured version behavior unchanged.
- [x] Verify that `StateSeekAgent()` with default arguments behaves as `StateSeekAgent_full`.

---

### Task 4: Implement Ablation Agent Variants

**Files:**
- Update: `run_experiment.py`

- [x] Instantiate and run:
  - `StateSeekAgent_full`
  - `StateSeekAgent_no_person_state`
  - `StateSeekAgent_no_device_state`
  - `StateSeekAgent_no_evidence_buffer`
  - `StateSeekAgent_no_risk_score`
  - `StateSeekAgent_no_recheck`
- [x] Ensure each variant has a unique `name` so results are distinguishable.

---

### Task 5: Extend Evaluator Metrics

**Files:**
- Update: `src/eval/evaluator.py`
- Update: `src/eval/metrics.py` (if needed)

- [x] Keep existing metrics: Alarm Accuracy, Detection Delay, Evidence Correctness, Causal Validity, Tool Cost, Early Alarm Gap, Violation Type Accuracy.
- [x] Add:
  - False Alarm Rate
  - Missed Alarm Rate
  - Early Alarm Rate
  - Late Alarm Rate
  - Normal Accuracy
  - Violation Recall
  - Useful Recheck Rate
- [x] Implement per-task-type grouping in `evaluate_by_task_type()` or equivalent.
- [x] Provide aggregate helpers for main agents, ablation agents, and task-type breakdowns.

---

### Task 6: Update Experiment Runner Output

**Files:**
- Update: `run_experiment.py`
- Update: `src/utils/pretty_print.py` (if needed)

- [x] Table 1: Main Agent Overall Results (`SummaryAgent`, `RuleOnlyStreamingAgent`, `StateSeekAgent_full`).
- [x] Table 2: Per-Task-Type Grouped Results.
- [x] Table 3: StateSeek Ablation Results (all six variants).
- [x] Table 4: Failure Case Summary (漏报, 误报, 过早报警, evidence issues, causal issues, type errors).
- [x] Print a final `Second-Stage Conclusion` block (max 8 sentences) answering the six questions from `docs/design01.md` section 14.

---

### Task 7: Save Second-Run Results JSON

**Files:**
- Create: `outputs/second_run_results.json`

- [x] Save the full results object containing at least:
  - `main_agent_results`
  - `task_type_results`
  - `ablation_results`
  - `failure_cases`
  - `stateseek_vs_ruleonly_advantage_cases`
  - `streaming_constraint_check`
  - `metadata` with `episode_count`, `agent_count`, and description.

---

### Task 8: Add and Update Tests

**Files:**
- Update: `tests/test_env_streaming_constraint.py`
- Create/Update: `tests/test_rule_only_agent.py`
- Create/Update: `tests/test_stateseek_ablation.py`
- Create/Update: `tests/test_normal_episodes.py`
- Create/Update: `tests/test_delayed_violation.py`
- Create/Update: `tests/test_low_confidence_recheck.py`

- [x] Verify no future stream access for all agents.
- [x] Verify `get_recent_history` never returns future windows.
- [x] Verify ground truth is not exposed to agents.
- [x] Verify `evidence_t <= alarm_time` for all results.
- [x] Test that `StateSeekAgent_full` does **not** alarm on `normal_no_violation` episodes.
- [x] Test that `StateSeekAgent_full` does **not** alarm before `earliest_valid_alarm_time` on `delayed_violation` episodes.
- [x] Test that `StateSeekAgent_full` performs recheck/detector on `ambiguous=true` and `confidence < 0.6` instead of alarming immediately.
- [x] Test that `RuleOnlyStreamingAgent` catches clear rule violations.
- [x] Test that `RuleOnlyStreamingAgent` does not use `risk_score` and does not actively recheck.

---

### Task 9: Update README

**Files:**
- Update: `README.md`

- [x] Add Stage-2 enhancement goals.
- [x] Document the new harder episode types.
- [x] Document `RuleOnlyStreamingAgent`.
- [x] Document StateSeek ablation versions.
- [x] Explain the new metrics.
- [x] Explain how to run the second-stage experiment.
- [x] Explain how to interpret the four output tables and `second_run_results.json`.

---

### Task 10: Verification and Acceptance

- [x] Run `python run_experiment.py` successfully.
- [x] Run `pytest` successfully.
- [x] Confirm at least 24 episodes exist in `data/episodes/`.
- [x] Confirm output contains `SummaryAgent`, `RuleOnlyStreamingAgent`, and `StateSeekAgent_full`.
- [x] Confirm output contains at least 5 StateSeek ablation variants.
- [x] Confirm `normal_no_violation` and `noisy_normal` episodes are present.
- [x] Confirm `delayed_violation` and `low_confidence_ambiguous` episodes are present.
- [x] Confirm `outputs/second_run_results.json` is generated.
- [x] Confirm README is updated.
