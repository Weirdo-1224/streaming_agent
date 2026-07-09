from collections import defaultdict

from src.eval.metrics import safe_mean


class Evaluator:
    def evaluate_episode(self, episode: dict, agent_result: dict) -> dict:
        ground_truth = episode["ground_truth"]
        alarm = agent_result.get("alarm") or {"alarm": False}
        alarmed = bool(alarm.get("alarm"))
        gt_violation = bool(ground_truth.get("violation"))
        pred_evidence = set(alarm.get("evidence", [])) if alarmed else set()
        required_evidence = set(ground_truth.get("required_evidence", []))
        alarm_time = alarm.get("alarm_time") if alarmed else None

        if required_evidence:
            evidence_correctness = len(pred_evidence & required_evidence) / len(required_evidence)
        else:
            evidence_correctness = 1.0 if not pred_evidence else 0.0

        return {
            "episode_id": episode["episode_id"],
            "agent_name": agent_result["agent_name"],
            "alarm": alarmed,
            "alarm_correct": gt_violation == alarmed,
            "detection_delay": (alarm_time - ground_truth["violation_onset_time"]) if alarmed and gt_violation else None,
            "evidence_correctness": evidence_correctness,
            "causal_valid": all(t <= alarm_time for t in pred_evidence) if alarmed else True,
            "total_tool_cost": agent_result.get("total_tool_cost", 0),
            "early_alarm_gap": (alarm_time - ground_truth["earliest_valid_alarm_time"]) if alarmed else None,
            "violation_type_correct": (
                alarm.get("violation_type") == ground_truth.get("violation_type") if alarmed else not gt_violation
            ),
        }

    def evaluate_all(self, evaluated_results: list[dict]) -> dict:
        grouped = defaultdict(list)
        for result in evaluated_results:
            grouped[result["agent_name"]].append(result)

        aggregate = {}
        for agent_name, rows in grouped.items():
            aggregate[agent_name] = {
                "alarm_accuracy": safe_mean([1 if row["alarm_correct"] else 0 for row in rows]),
                "avg_delay": safe_mean([row["detection_delay"] for row in rows]),
                "evidence_accuracy": safe_mean([row["evidence_correctness"] for row in rows]),
                "causal_validity": safe_mean([1 if row["causal_valid"] else 0 for row in rows]),
                "avg_cost": safe_mean([row["total_tool_cost"] for row in rows]),
                "violation_type_accuracy": safe_mean([1 if row["violation_type_correct"] else 0 for row in rows]),
            }
        return aggregate
