from src.eval.evaluator import Evaluator


def test_policy_metrics_only_count_active_evidence_calls_and_check_policy_timing():
    rows = [
        {
            "total_tool_calls": 6,
            "called_tools": [
                "observe_current_window",
                "query_rule",
                "continue",
                "zoom_region",
                "detector",
                "query_sensor",
            ],
            "active_evidence_calls": [
                {
                    "type": "zoom_region",
                    "time": 2,
                    "policy_match": True,
                    "unnecessary": False,
                },
                {
                    "type": "detector",
                    "time": 2,
                    "policy_match": False,
                    "unnecessary": True,
                },
                {
                    "type": "query_sensor",
                    "time": 3,
                    "policy_match": False,
                    "unnecessary": True,
                },
            ],
        },
    ]

    stats = Evaluator()._aggregate_rows(rows)

    assert stats["unnecessary_active_tool_rate"] == 2 / 3
    assert stats["tool_policy_precision"] == 1 / 3


def test_evaluate_episode_records_only_active_evidence_calls():
    episode = {
        "episode_id": "policy_episode",
        "ground_truth": {"violation": False, "required_evidence": [], "required_tools": []},
        "decision_expectation": {"should_seek_evidence": False},
        "tool_policy": {
            "acceptable_tools": [],
            "forbidden_redundant_tools": ["detector"],
        },
    }
    result = {
        "episode_id": "policy_episode",
        "agent_name": "Agent",
        "alarm": {"alarm": False},
        "actions": [
            {"type": "observe_current_window", "time": 1},
            {"type": "query_rule", "time": 1},
            {"type": "detector", "time": 1},
            {"type": "continue", "time": 1},
        ],
    }

    metrics = Evaluator().evaluate_episode(episode, result)

    assert metrics["active_evidence_calls"] == [
        {"type": "detector", "time": 1, "unnecessary": True, "policy_match": False}
    ]