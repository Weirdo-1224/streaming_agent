from collections import defaultdict

from src.eval.metrics import safe_mean

RECHECK_ACTIONS = {"get_recent_history", "detector"}
ACTIVE_EVIDENCE_TOOLS = {"detector", "zoom_region", "query_sensor", "get_recent_history", "query_rule_detail"}
MAIN_AGENT_NAMES = {"SummaryAgent", "RuleOnlyStreamingAgent", "StateSeekAgent_full"}
CONFLICT_RESOLUTION_TOOLS = {"detector", "query_sensor"}
LAMBDA_001 = 0.01
LAMBDA_002 = 0.02
LAMBDA_005 = 0.05


def _cost_normalized_score(alarm_correct: bool, total_cost: float, lambda_cost: float) -> float:
    return (1.0 if alarm_correct else 0.0) - lambda_cost * total_cost


class Evaluator:
    def evaluate_episode(self, episode: dict, agent_result: dict) -> dict:
        ground_truth = episode["ground_truth"]
        alarm = agent_result.get("alarm") or {"alarm": False}
        alarmed = bool(alarm.get("alarm"))
        gt_violation = bool(ground_truth.get("violation"))
        pred_evidence = set(alarm.get("evidence", [])) if alarmed else set()
        required_evidence = set(ground_truth.get("required_evidence", []))
        alarm_time = alarm.get("alarm_time") if alarmed else None
        earliest_valid = ground_truth.get("earliest_valid_alarm_time")

        required_tools = set(ground_truth.get("required_tools", []))
        actions = agent_result.get("actions", [])
        called_tool_types = {
            action.get("type") for action in actions if isinstance(action, dict)
        }
        called_required_tools = called_tool_types & required_tools
        total_tool_calls = len(actions)
        should_seek_evidence = bool(
            episode.get("decision_expectation", {}).get("should_seek_evidence", False)
        )
        useful_tool_calls = sum(
            1
            for action in actions
            if isinstance(action, dict) and action.get("type") in required_tools
        )
        tool_policy = episode.get("tool_policy", {})
        acceptable_tools = set(tool_policy.get("acceptable_tools", []))
        forbidden_tools = set(tool_policy.get("forbidden_redundant_tools", []))
        required_tool_time = tool_policy.get("required_tool_time")
        active_evidence_calls = []
        for action in actions:
            if not isinstance(action, dict) or action.get("type") not in ACTIVE_EVIDENCE_TOOLS:
                continue
            action_type = action["type"]
            action_time = action.get("time")
            active_evidence_calls.append(
                {
                    "type": action_type,
                    "time": action_time,
                    "unnecessary": (not should_seek_evidence) or action_type in forbidden_tools,
                    "policy_match": action_type in acceptable_tools
                    and (required_tool_time is None or action_time == required_tool_time),
                }
            )

        if required_evidence:
            evidence_correctness = len(pred_evidence & required_evidence) / len(required_evidence)
        else:
            evidence_correctness = 1.0 if not pred_evidence else 0.0

        recheck_count = sum(
            1
            for action in actions
            if isinstance(action, dict) and action.get("type") in RECHECK_ACTIONS
        )

        violation_intervals = ground_truth.get("violation_intervals", [])
        latest_useful = ground_truth.get("latest_useful_alarm_time")
        alarm_in_valid_interval = alarmed and any(
            start <= alarm_time <= end for start, end in violation_intervals
        )
        is_early = bool(alarmed and earliest_valid is not None and alarm_time < earliest_valid)
        is_late = bool(
            alarmed
            and (
                (latest_useful is not None and alarm_time > latest_useful)
                or (latest_useful is None and earliest_valid is not None and alarm_time > earliest_valid)
            )
        )
        if violation_intervals:
            alarm_correct = alarm_in_valid_interval
            is_missed_alarm = gt_violation and not alarm_in_valid_interval
            is_false_alarm = alarmed and not alarm_in_valid_interval
        else:
            alarm_correct = gt_violation == alarmed
            is_missed_alarm = not alarmed and gt_violation
            is_false_alarm = alarmed and not gt_violation

        active_seeking_success = bool(
            required_tools and called_required_tools and alarm_correct
        )
        required_tool_recall = (
            len(called_required_tools) / len(required_tools) if required_tools else None
        )
        useful_tool_call_rate = (
            useful_tool_calls / total_tool_calls if total_tool_calls else None
        )
        conflict_resolution_correct = bool(
            episode.get("task_type") == "conflicting_state_episode"
            and bool(called_tool_types & CONFLICT_RESOLUTION_TOOLS)
            and alarm_correct
        )
        early_alarm_severity = (
            (earliest_valid - alarm_time)
            if alarmed and earliest_valid is not None and is_early
            else None
        )

        total_tool_cost = agent_result.get("total_tool_cost", 0)

        return {
            "episode_id": episode["episode_id"],
            "task_type": episode.get("task_type", "unknown"),
            "agent_name": agent_result["agent_name"],
            "alarm": alarmed,
            "alarm_correct": alarm_correct,
            "is_violation": gt_violation,
            "is_false_alarm": is_false_alarm,
            "is_missed_alarm": is_missed_alarm,
            "is_early_alarm": is_early,
            "is_late_alarm": is_late,
            "detection_delay": (
                (alarm_time - ground_truth["violation_onset_time"]) if alarmed and gt_violation else None
            ),
            "evidence_correctness": evidence_correctness,
            "causal_valid": all(t <= alarm_time for t in pred_evidence) if alarmed else True,
            "total_tool_cost": total_tool_cost,
            "early_alarm_gap": (alarm_time - earliest_valid) if alarmed and earliest_valid is not None else None,
            "violation_type_correct": (
                alarm.get("violation_type") == ground_truth.get("violation_type")
                if alarmed
                else not gt_violation
            ),
            "recheck_count": recheck_count,
            "has_recheck": recheck_count > 0,
            "alarm_time": alarm_time,
            "earliest_valid_alarm_time": earliest_valid,
            "required_tools": sorted(required_tools),
            "called_tools": sorted(called_tool_types),
            "active_seeking_success": active_seeking_success,
            "required_tool_recall": required_tool_recall,
            "total_tool_calls": total_tool_calls,
            "should_seek_evidence": should_seek_evidence,
            "active_evidence_calls": active_evidence_calls,
            "unnecessary_tool_call": bool(any(call["unnecessary"] for call in active_evidence_calls)),
            "effective_tool_call": bool(any(call["policy_match"] for call in active_evidence_calls)),
            "useful_tool_calls": useful_tool_calls,
            "useful_tool_call_rate": useful_tool_call_rate,
            "conflict_resolution_correct": conflict_resolution_correct,
            "early_alarm_severity": early_alarm_severity,
            "cost_normalized_score_0_01": _cost_normalized_score(
                alarm_correct, total_tool_cost, LAMBDA_001
            ),
            "cost_normalized_score_0_02": _cost_normalized_score(
                alarm_correct, total_tool_cost, LAMBDA_002
            ),
            "cost_normalized_score_0_05": _cost_normalized_score(
                alarm_correct, total_tool_cost, LAMBDA_005
            ),
        }

    def _aggregate_rows(self, rows: list[dict]) -> dict:
        n = len(rows)
        non_violations = [row for row in rows if not row.get("is_violation", False)]
        violations = [row for row in rows if row.get("is_violation", False)]
        alarmed_with_earliest = [
            row for row in rows if row.get("alarm", False) and row.get("earliest_valid_alarm_time") is not None
        ]
        recheck_rows = [row for row in rows if row.get("has_recheck", False)]
        seeking_rows = [row for row in rows if row.get("required_tools")]
        conflict_rows = [
            row for row in rows if row.get("task_type") == "conflicting_state_episode"
        ]
        early_severity_rows = [
            row for row in rows if row.get("early_alarm_severity") is not None
        ]

        false_alarm_rate = (
            sum(1 for row in non_violations if row.get("alarm", False)) / len(non_violations)
            if non_violations
            else None
        )
        missed_alarm_rate = (
            sum(1 for row in violations if not row.get("alarm", False)) / len(violations) if violations else None
        )
        early_alarm_rate = (
            sum(1 for row in alarmed_with_earliest if row.get("is_early_alarm", False))
            / len(alarmed_with_earliest)
            if alarmed_with_earliest
            else None
        )
        late_alarm_rate = (
            sum(1 for row in alarmed_with_earliest if row.get("is_late_alarm", False))
            / len(alarmed_with_earliest)
            if alarmed_with_earliest
            else None
        )
        normal_accuracy = (
            sum(1 for row in non_violations if not row.get("alarm", False)) / len(non_violations)
            if non_violations
            else None
        )
        violation_recall = (
            sum(1 for row in violations if row.get("alarm", False)) / len(violations) if violations else None
        )
        useful_recheck_rate = (
            sum(1 for row in recheck_rows if row.get("alarm_correct", False)) / len(recheck_rows)
            if recheck_rows
            else None
        )
        active_seeking_success_rate = (
            sum(1 for row in seeking_rows if row.get("active_seeking_success", False))
            / len(seeking_rows)
            if seeking_rows
            else None
        )
        avg_required_tool_recall = safe_mean(
            [row.get("required_tool_recall") for row in seeking_rows]
        )
        useful_tool_call_rate = safe_mean(
            [
                row.get("useful_tool_call_rate")
                for row in rows
                if row.get("total_tool_calls", 0)
            ]
        )
        conflict_resolution_accuracy = (
            sum(
                1 for row in conflict_rows if row.get("conflict_resolution_correct", False)
            )
            / len(conflict_rows)
            if conflict_rows
            else None
        )
        avg_early_alarm_severity = safe_mean(
            [row.get("early_alarm_severity") for row in early_severity_rows]
        )
        active_calls = [
            call for row in rows for call in row.get("active_evidence_calls", [])
        ]
        unnecessary_active_tool_rate = (
            sum(1 for call in active_calls if call.get("unnecessary", False)) / len(active_calls)
            if active_calls else None
        )
        tool_policy_precision = (
            sum(1 for call in active_calls if call.get("policy_match", False)) / len(active_calls)
            if active_calls else None
        )

        return {
            "count": n,
            "alarm_accuracy": safe_mean([1 if row.get("alarm_correct", False) else 0 for row in rows]),
            "avg_delay": safe_mean([row.get("detection_delay") for row in rows]),
            "evidence_accuracy": safe_mean([row.get("evidence_correctness") for row in rows]),
            "causal_validity": safe_mean([1 if row.get("causal_valid", False) else 0 for row in rows]),
            "avg_cost": safe_mean([row.get("total_tool_cost", 0) for row in rows]),
            "violation_type_accuracy": safe_mean(
                [1 if row.get("violation_type_correct", False) else 0 for row in rows]
            ),
            "false_alarm_rate": false_alarm_rate,
            "missed_alarm_rate": missed_alarm_rate,
            "early_alarm_rate": early_alarm_rate,
            "late_alarm_rate": late_alarm_rate,
            "normal_accuracy": normal_accuracy,
            "violation_recall": violation_recall,
            "useful_recheck_rate": useful_recheck_rate,
            "active_seeking_success_rate": active_seeking_success_rate,
            "required_tool_recall": avg_required_tool_recall,
            "useful_tool_call_rate": useful_tool_call_rate,
            "conflict_resolution_accuracy": conflict_resolution_accuracy,
            "cost_normalized_score_0_01": safe_mean(
                [row.get("cost_normalized_score_0_01") for row in rows]
            ),
            "cost_normalized_score_0_02": safe_mean(
                [row.get("cost_normalized_score_0_02") for row in rows]
            ),
            "cost_normalized_score_0_05": safe_mean(
                [row.get("cost_normalized_score_0_05") for row in rows]
            ),
            "avg_early_alarm_severity": avg_early_alarm_severity,
            "unnecessary_active_tool_rate": unnecessary_active_tool_rate,
            "tool_policy_precision": tool_policy_precision,
            "unnecessary_tool_rate": unnecessary_active_tool_rate,
            "tool_precision": tool_policy_precision,
        }

    def evaluate_all(self, evaluated_results: list[dict]) -> dict:
        grouped = defaultdict(list)
        for result in evaluated_results:
            grouped[result["agent_name"]].append(result)
        return {agent_name: self._aggregate_rows(rows) for agent_name, rows in grouped.items()}

    def evaluate_by_task_type(self, evaluated_results: list[dict]) -> dict:
        grouped = defaultdict(lambda: defaultdict(list))
        for result in evaluated_results:
            grouped[result["agent_name"]][result["task_type"]].append(result)
        return {
            agent_name: {
                task_type: self._aggregate_rows(rows) for task_type, rows in task_groups.items()
            }
            for agent_name, task_groups in grouped.items()
        }

    def evaluate_main_agents(
        self, evaluated_results: list[dict], main_names: set[str] | None = None
    ) -> dict:
        if main_names is None:
            main_names = MAIN_AGENT_NAMES
        filtered = [result for result in evaluated_results if result["agent_name"] in main_names]
        return self.evaluate_all(filtered)

    def evaluate_active_seeking_episodes(self, evaluated_results: list[dict]) -> dict:
        filtered = [
            result for result in evaluated_results
            if result.get("should_seek_evidence") or result.get("active_evidence_calls")
        ]
        return self.evaluate_all(filtered)

    def evaluate_ablation_agents(self, evaluated_results: list[dict]) -> dict:
        filtered = [
            result
            for result in evaluated_results
            if result["agent_name"] == "StateSeekAgent_full"
            or result["agent_name"].startswith("StateSeekAgent_no_")
        ]
        return self.evaluate_all(filtered)

    def evaluate_ablation_by_task_type(self, evaluated_results: list[dict]) -> dict:
        filtered = [
            result
            for result in evaluated_results
            if result["agent_name"] == "StateSeekAgent_full"
            or result["agent_name"].startswith("StateSeekAgent_no_")
        ]
        return self.evaluate_by_task_type(filtered)
