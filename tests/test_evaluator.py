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
