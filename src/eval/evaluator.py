from collections import defaultdict

from src.eval.metrics import safe_mean

RECHECK_ACTIONS = {"get_recent_history", "detector"}
MAIN_AGENT_NAMES = {"SummaryAgent", "RuleOnlyStreamingAgent", "StateSeekAgent_full"}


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

        if required_evidence:
            evidence_correctness = len(pred_evidence & required_evidence) / len(required_evidence)
        else:
            evidence_correctness = 1.0 if not pred_evidence else 0.0

        recheck_count = sum(
            1 for action in agent_result.get("actions", []) if action.get("type") in RECHECK_ACTIONS
        )

        is_early = False
        is_late = False
        if alarmed and earliest_valid is not None:
            is_early = alarm_time < earliest_valid
            is_late = alarm_time > earliest_valid

        return {
            "episode_id": episode["episode_id"],
            "task_type": episode.get("task_type", "unknown"),
            "agent_name": agent_result["agent_name"],
            "alarm": alarmed,
            "alarm_correct": gt_violation == alarmed,
            "is_violation": gt_violation,
            "is_false_alarm": alarmed and not gt_violation,
            "is_missed_alarm": not alarmed and gt_violation,
            "is_early_alarm": is_early,
            "is_late_alarm": is_late,
            "detection_delay": (
                (alarm_time - ground_truth["violation_onset_time"]) if alarmed and gt_violation else None
            ),
            "evidence_correctness": evidence_correctness,
            "causal_valid": all(t <= alarm_time for t in pred_evidence) if alarmed else True,
            "total_tool_cost": agent_result.get("total_tool_cost", 0),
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
        }

    def _aggregate_rows(self, rows: list[dict]) -> dict:
        n = len(rows)
        non_violations = [row for row in rows if not row["is_violation"]]
        violations = [row for row in rows if row["is_violation"]]
        alarmed_with_earliest = [
            row for row in rows if row["alarm"] and row["earliest_valid_alarm_time"] is not None
        ]
        recheck_rows = [row for row in rows if row["has_recheck"]]

        false_alarm_rate = (
            sum(1 for row in non_violations if row["alarm"]) / len(non_violations)
            if non_violations
            else None
        )
        missed_alarm_rate = (
            sum(1 for row in violations if not row["alarm"]) / len(violations) if violations else None
        )
        early_alarm_rate = (
            sum(1 for row in alarmed_with_earliest if row["is_early_alarm"])
            / len(alarmed_with_earliest)
            if alarmed_with_earliest
            else None
        )
        late_alarm_rate = (
            sum(1 for row in alarmed_with_earliest if row["is_late_alarm"])
            / len(alarmed_with_earliest)
            if alarmed_with_earliest
            else None
        )
        normal_accuracy = (
            sum(1 for row in non_violations if not row["alarm"]) / len(non_violations)
            if non_violations
            else None
        )
        violation_recall = (
            sum(1 for row in violations if row["alarm"]) / len(violations) if violations else None
        )
        useful_recheck_rate = (
            sum(1 for row in recheck_rows if row["alarm_correct"]) / len(recheck_rows)
            if recheck_rows
            else None
        )

        return {
            "count": n,
            "alarm_accuracy": safe_mean([1 if row["alarm_correct"] else 0 for row in rows]),
            "avg_delay": safe_mean([row["detection_delay"] for row in rows]),
            "evidence_accuracy": safe_mean([row["evidence_correctness"] for row in rows]),
            "causal_validity": safe_mean([1 if row["causal_valid"] else 0 for row in rows]),
            "avg_cost": safe_mean([row["total_tool_cost"] for row in rows]),
            "violation_type_accuracy": safe_mean(
                [1 if row["violation_type_correct"] else 0 for row in rows]
            ),
            "false_alarm_rate": false_alarm_rate,
            "missed_alarm_rate": missed_alarm_rate,
            "early_alarm_rate": early_alarm_rate,
            "late_alarm_rate": late_alarm_rate,
            "normal_accuracy": normal_accuracy,
            "violation_recall": violation_recall,
            "useful_recheck_rate": useful_recheck_rate,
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

    def evaluate_ablation_agents(self, evaluated_results: list[dict]) -> dict:
        filtered = [
            result
            for result in evaluated_results
            if result["agent_name"] == "StateSeekAgent_full"
            or result["agent_name"].startswith("StateSeekAgent_no_")
        ]
        return self.evaluate_all(filtered)
