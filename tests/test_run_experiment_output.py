from run_experiment import _build_task_type_rows


def _stats():
    return {
        "count": 1,
        "alarm_accuracy": 1.0,
        "false_alarm_rate": 0.0,
        "missed_alarm_rate": None,
        "evidence_accuracy": 1.0,
        "causal_validity": 1.0,
        "violation_type_accuracy": 1.0,
        "avg_cost": 1.0,
    }


def test_task_type_rows_include_main_agent_comparison():
    rows = _build_task_type_rows(
        {
            "SummaryAgent": {"normal_no_violation": _stats()},
            "RuleOnlyStreamingAgent": {"normal_no_violation": _stats()},
            "StateSeekAgent_full": {"normal_no_violation": _stats()},
            "StateSeekAgent_no_recheck": {"normal_no_violation": _stats()},
        }
    )

    agents = {row["Agent"] for row in rows}

    assert "SummaryAgent" in agents
    assert "RuleOnlyStreamingAgent" in agents
    assert "StateSeekAgent_full" in agents
    assert "StateSeekAgent_no_recheck" in agents