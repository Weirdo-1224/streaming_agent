from src.eval.evaluator import Evaluator


def test_evaluator_computes_alarm_metrics():
    episode = {
        "episode_id": "ep",
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [0, 1, 2],
        },
    }
    result = {
        "episode_id": "ep",
        "agent_name": "Agent",
        "alarm": {
            "alarm": True,
            "alarm_time": 3,
            "violation_type": "procedure_order_error",
            "evidence": [1, 2, 3],
        },
        "total_tool_cost": 7,
    }

    metrics = Evaluator().evaluate_episode(episode, result)

    assert metrics["alarm_correct"] is True
    assert metrics["detection_delay"] == 1
    assert metrics["evidence_correctness"] == 2 / 3
    assert metrics["causal_valid"] is True
    assert metrics["early_alarm_gap"] == 1
    assert metrics["violation_type_correct"] is True


def test_ablation_results_include_full_stateseek_variant():
    evaluated = [
        {"agent_name": "StateSeekAgent_full", "alarm_correct": True, "detection_delay": 0, "evidence_correctness": 1.0, "causal_valid": True, "total_tool_cost": 1, "violation_type_correct": True, "is_violation": True, "alarm": True, "earliest_valid_alarm_time": 0, "is_early_alarm": False, "is_late_alarm": False, "has_recheck": False},
        {"agent_name": "StateSeekAgent_no_device_state", "alarm_correct": False, "detection_delay": None, "evidence_correctness": 0.0, "causal_valid": True, "total_tool_cost": 1, "violation_type_correct": False, "is_violation": True, "alarm": False, "earliest_valid_alarm_time": 0, "is_early_alarm": False, "is_late_alarm": False, "has_recheck": False},
    ]

    results = Evaluator().evaluate_ablation_agents(evaluated)

    assert "StateSeekAgent_full" in results
    assert "StateSeekAgent_no_device_state" in results