from run_experiment import _build_active_seeking_rows, _build_task_type_rows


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

def test_active_seeking_rows_expose_explicit_stage_4_1_tool_metric_names():
    stats = {
        "StateSeekAgent_full": {
            "count": 1,
            "active_seeking_success_rate": 1.0,
            "required_tool_recall": 1.0,
            "useful_tool_call_rate": 0.25,
            "unnecessary_active_tool_rate": 0.5,
            "tool_policy_precision": 0.75,
            "alarm_accuracy": 1.0,
            "evidence_accuracy": 1.0,
            "conflict_resolution_accuracy": None,
            "avg_cost": 3.0,
            "cost_normalized_score_0_02": 0.94,
        }
    }

    row = _build_active_seeking_rows(stats)[0]

    assert row["LegacyUsefulToolRate"] == "0.25"
    assert row["UnnecessaryActiveToolRate"] == "0.50"
    assert row["ToolPolicyPrecision"] == "0.75"