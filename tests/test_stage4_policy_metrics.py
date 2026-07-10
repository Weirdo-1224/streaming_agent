from src.eval.evaluator import Evaluator


def test_policy_metrics_distinguish_unnecessary_and_effective_tool_calls():
    rows = [
        {
            "total_tool_calls": 1,
            "called_tools": ["detector"],
            "should_seek_evidence": False,
            "active_seeking_success": False,
            "alarm_correct": True,
        },
        {
            "total_tool_calls": 1,
            "called_tools": ["zoom_region"],
            "should_seek_evidence": True,
            "active_seeking_success": True,
            "alarm_correct": True,
        },
    ]

    stats = Evaluator()._aggregate_rows(rows)

    assert stats["unnecessary_tool_rate"] == 0.5
    assert stats["tool_precision"] == 0.5
