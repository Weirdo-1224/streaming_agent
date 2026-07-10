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
