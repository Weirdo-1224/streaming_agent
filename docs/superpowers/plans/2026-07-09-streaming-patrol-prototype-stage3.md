# Streaming Patrol Prototype Stage-3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Cross-session rule:** As you complete each sub-task, immediately update this file by changing `- [ ]` to `- [x]` for the completed item. This plan file is the single source of truth for progress across conversations. Do not rely solely on an internal todo list.
>
> **Current status:** Task 1 not started. Start from Task 1 in the next session.

**Goal:** Enhance the existing Python prototype described in `docs/design02.md`. Do not rebuild the project. Upgrade the environment with hidden tool evidence, add active-evidence-seeking episodes, and enhance evaluation metrics.

**Prerequisites:** Stage 2 (`docs/design01.md`) is complete and `python run_experiment.py` + `pytest` pass.

**Architecture:** The strict streaming environment, rule-based agents, evaluator, and JSON episode data remain the same. New components are additive.

**Tech Stack:** Python 3.10+, standard library, `tabulate`, `pytest`.

---

### Task 1: Extend Action Definitions

**Files:**
- Update: `src/env/action.py`

- [x] Add action constants for `ZOOM_REGION`, `QUERY_SENSOR`, `QUERY_RULE_DETAIL`.
- [x] Keep existing action constants (`OBSERVE_CURRENT_WINDOW`, `GET_RECENT_HISTORY`, `QUERY_PROCEDURE`, `QUERY_RULE`, `DETECTOR`, `RAISE_ALARM`, `CONTINUE`).
- [x] Update `validate_action()` (if implemented) to accept the new action types and required parameters (`target`, `device_id`, `rule_id`).

---

### Task 2: Upgrade StreamingPatrolEnv with Hidden Tool Results

**Files:**
- Update: `src/env/streaming_patrol_env.py`

- [x] Extend each stream window to optionally contain `hidden_tool_results` with keys: `detector`, `zoom`, `sensor`, `history`, `rule_detail`.
- [x] Implement `sanitize_observation(raw_obs)` that removes `hidden_tool_results` and `ground_truth` before returning observations to agents.
- [x] Ensure `observe_current_window()` returns only the sanitized current window.
- [x] Ensure `get_recent_history(k)` returns sanitized past windows; only include `hidden_tool_results["history"]` when the agent explicitly calls `get_recent_history`.
- [x] Implement `detector` action returning `current_window["hidden_tool_results"]["detector"]` or `{"available": False}`.
- [x] Implement `zoom_region` action returning `current_window["hidden_tool_results"]["zoom"]` or `{"available": False}`.
- [x] Implement `query_sensor` action returning `current_window["hidden_tool_results"]["sensor"]` or `{"available": False}`.
- [x] Implement `query_rule_detail` action returning static rule details only; never leak hidden state/sensor/detector data.
- [x] Extend `tool_costs` to include `query_rule_detail: 2`, `detector: 3`, `zoom_region: 3`, `query_sensor: 3`.
- [x] Verify the strict streaming constraint still holds: agents can only access `stream[0:t]` at time `t`.

---

### Task 3: Add Stage-3 Harder Episodes

**Files:**
- Add: `data/episodes/partial_observation_violation_*.json` (2 files, suggest 2鈥?)
- Add: `data/episodes/conflicting_state_episode_*.json` (2 files, suggest 2鈥?)
- Add: `data/episodes/delayed_evidence_episode_*.json` (2 files, suggest 2鈥?)
- Add: `data/episodes/distractor_rule_episode_*.json` (2 files, suggest 2鈥?)
- Add: `data/episodes/active_recheck_required_*.json` (2 files, suggest 2鈥?)
- Update: `scripts/generate_stage2_episodes.py` or create `scripts/generate_stage3_episodes.py`

- [x] Keep all existing 24 Stage-2 episodes unchanged.
- [x] Add at least 10 new Stage-3 episodes so the total is at least 34 (suggest 44).
- [x] Each new task type must have at least 2 episodes with mechanistically distinct designs (different procedures, tool dependencies, or distractor patterns).
- [x] `partial_observation_violation`: violation confirmable only via `detector` or `zoom_region`.
- [x] `conflicting_state_episode`: sensor/video/device state conflicts resolvable only via `detector` or `query_sensor`.
- [x] `delayed_evidence_episode`: suspected violation early, but `earliest_valid_alarm_time` is delayed until detector confirms.
- [x] `distractor_rule_episode`: multiple persons/devices, correct entity binding required to avoid false alarm or catch true violation.
- [x] `active_recheck_required`: hidden evidence does **not** appear in later stream windows; agent must call a tool at the right time or miss the violation.
- [x] Each new episode includes `ground_truth.required_tools` listing the tool(s) needed for confirmation.
- [x] Each new episode includes optional fields: `ambiguous`, `possible_events`, `tool_hint`, `difficulty`, `expected_behavior`.

---

### Task 4: Keep RuleOnlyStreamingAgent Simple

**Files:**
- Update: `src/agents/rule_only_agent.py` (if needed)

- [x] RuleOnlyStreamingAgent continues to use only `observe_current_window`, `query_procedure`, `query_rule`.
- [x] RuleOnlyStreamingAgent must **not** call `detector`, `zoom_region`, `query_sensor`, or `query_rule_detail`.
- [x] RuleOnlyStreamingAgent continues to judge only from explicitly visible `person_state`, `device_state`, `region_state` in sanitized observations.
- [x] On ambiguous/low-confidence observations, RuleOnlyStreamingAgent continues to `continue`.

---

### Task 5: Enhance StateSeekAgent for Active Tool Selection

**Files:**
- Update: `src/agents/stateseek_agent.py`
- Update: `src/memory/state_memory.py` (if needed)

- [x] StateSeekAgent may call `detector`, `zoom_region`, `query_sensor`, `get_recent_history`, `query_rule_detail` when uncertainty or risk justifies it.
- [x] Document that the first-version tool selection is a heuristic approximation of an uncertainty/value-based policy.
- [x] Trigger `detector` on: `ambiguous=True`, `confidence < 0.6`, `observed_event == "unknown"`, `possible_events` contains high-risk events, or potential rule conflict.
- [x] Trigger `zoom_region` when multiple devices appear, target object is uncertain, or wrong-object risk is high.
- [x] Trigger `query_sensor` when device state conflicts exist or state changed without clear visual action.
- [x] Implement a simple tool budget: default `MAX_TOOL_BUDGET = 20` per episode.
- [x] Only call high-cost tools when estimated `tool_value = risk_score + uncertainty_score + evidence_gap_score - 0.1 * tool_cost > 0.5`.
- [x] Avoid redundant tool calls: if one tool already returns `confidence >= 0.85` evidence sufficient for alarm, do not call equivalent tools.
- [x] Implement fallback when a tool returns `{"available": False}` or low-confidence evidence: try alternative tools, mark pending risk, or continue; never alarm on insufficient evidence.
- [x] After `raise_alarm`, stop calling high-cost tools. In the current prototype runner, an alarm terminates the episode, so no further tool calls occur and only one alarm is counted per episode.
- [x] Integrate hidden evidence into `StateMemory`: update `completed_steps`, `person_state`, `device_state`, `region_state`, `evidence_buffer`, `risk_score`, and `conflicts`.
- [x] Ensure final alarm `evidence` uses original observation timestamps, not tool-call timestamps, and satisfies `evidence_t <= alarm_time`.

---

### Task 6: Extend Evaluator Metrics

**Files:**
- Update: `src/eval/evaluator.py`
- Update: `src/eval/metrics.py` (if needed)

- [x] Keep all Stage-2 metrics.
- [x] Add `Active Seeking Success Rate`: on episodes with `required_tools`, agent calls at least one required tool and alarms correctly.
- [x] Add `Required Tool Recall`: count of called required tools / count of `ground_truth.required_tools`.
- [x] Add `Useful Tool Call Rate`: useful tool calls / total tool calls (first version: useful = tool name is in `required_tools`).
- [x] Add `Conflict Resolution Accuracy`: on `conflicting_state_episode`, agent calls `detector` or `query_sensor` and judges correctly.
- [x] Add `Cost-Normalized Score` with `lambda_cost = 0.02`; optionally output `lambda_cost = 0.01` and `0.05` variants or `cost_benefit_ratio`.
- [x] Add `Early Alarm Severity`: `earliest_valid_alarm_time - alarm_time` when alarm is early.
- [x] Provide aggregate helpers for: main agents, active-seeking episodes, per-task-type breakdowns, and ablation agents (including per-task-type ablation sub-tables).

---

### Task 7: Update Experiment Runner Output

**Files:**
- Update: `run_experiment.py`
- Update: `src/utils/pretty_print.py` (if needed)

- [x] Table 1: Main Agent Overall Results (`SummaryAgent`, `RuleOnlyStreamingAgent`, `StateSeekAgent_full`) including `Cost-Normalized Score`.
- [x] Table 2: Active Seeking Results for required-tools episodes.
- [x] Table 3: Per-Task-Type Grouped Results including `Required Tool Recall`.
- [x] Table 4: StateSeek Ablation Results (six variants) including `Required Tool Recall`, `Useful Tool Call Rate`, `Conflict Resolution Acc`, `Cost-Normalized Score`.
- [x] Table 5: StateSeek vs RuleOnly Advantage Cases.
- [x] Print a final `Third-Stage Conclusion` block (max 10 sentences) answering the seven questions from `docs/design02.md` section 15.

---

### Task 8: Save Third-Run Results JSON

**Files:**
- Generate: `outputs/third_run_results.json` (runtime artifact under ignored `outputs/` directory)

- [x] Save the full results object containing at least:
  - `main_agent_results`
  - `active_seeking_results`
  - `task_type_results`
  - `ablation_results`
  - `advantage_cases`
  - `failure_cases`
  - `streaming_constraint_check`
  - `metadata` with `stage: 3`, `episode_count`, `agent_count`, and description.

---

### Task 9: Add and Update Tests

**Files:**
- Update: `tests/test_env_streaming_constraint.py`
- Create/Update: `tests/test_hidden_tool_results.py`
- Create/Update: `tests/test_rule_only_no_seeking.py`
- Create/Update: `tests/test_stateseek_active_seeking.py`
- Create/Update: `tests/test_delayed_evidence.py`
- Create/Update: `tests/test_conflict_resolution.py`

- [x] Verify `observe_current_window` never returns `hidden_tool_results` or `ground_truth`.
- [x] Verify `detector` action returns the correct hidden result when present and `{"available": False}` when absent.
- [x] Verify `zoom_region` and `query_sensor` actions similarly return hidden results or unavailable.
- [x] Verify `get_recent_history` only exposes `hidden_tool_results["history"]` and no other hidden results.
- [x] Verify RuleOnlyStreamingAgent actions do not include `detector`, `zoom_region`, or `query_sensor`.
- [x] Verify StateSeekAgent_full calls `detector` or `zoom_region` in `active_recheck_required` episodes.
- [x] Verify StateSeekAgent_full does not alarm before `earliest_valid_alarm_time` in `delayed_evidence_episode`.
- [x] Verify all evidence timestamps satisfy `evidence_t <= alarm_time`.
- [x] Verify streaming constraint holds for all agents on Stage-3 episodes.

---

### Task 10: Update README

**Files:**
- Update: `README.md`

- [x] Add Stage-3 enhancement goals.
- [x] Document the `hidden_tool_results` mechanism.
- [x] Document the five new active-evidence-seeking episode types.
- [x] Explain the difference between `RuleOnlyStreamingAgent` and `StateSeekAgent_full` in Stage 3.
- [x] Explain the new metrics (`Active Seeking Success Rate`, `Required Tool Recall`, `Useful Tool Call Rate`, `Conflict Resolution Accuracy`, `Cost-Normalized Score`, `Early Alarm Severity`).
- [x] Explain how to run the third-stage experiment.
- [x] Explain how to interpret the five output tables and `third_run_results.json`.
- [x] Clarify that the project is still a prototype using JSON event streams, not real video or LLM APIs.

---

### Task 11: Verification and Acceptance

- [x] Run `python run_experiment.py` successfully.
- [x] Run `pytest` successfully.
- [x] Confirm at least 34 episodes exist in `data/episodes/` (suggest 44).
- [x] Confirm output contains `SummaryAgent`, `RuleOnlyStreamingAgent`, and `StateSeekAgent_full`.
- [x] Confirm output contains at least 5 StateSeek ablation variants.
- [x] Confirm `observe_current_window` does not expose `hidden_tool_results`.
- [x] Confirm `detector`, `zoom_region`, `query_sensor` return hidden evidence when called.
- [x] Confirm `RuleOnlyStreamingAgent` does not call active-seeking tools.
- [x] Confirm `StateSeekAgent_full` calls active-seeking tools in `active_recheck_required` episodes.
- [x] Confirm output includes `Active Seeking Success Rate`, `Required Tool Recall`, `Useful Tool Call Rate`, and `Cost-Normalized Score`.
- [x] Confirm `outputs/third_run_results.json` is generated.
- [x] Confirm README is updated.
