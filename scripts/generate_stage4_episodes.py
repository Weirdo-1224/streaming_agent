"""Generate Stage-4 counterfactual and long-horizon JSON patrol episodes."""

import json
from pathlib import Path


OUTPUT_DIR = Path("data/episodes")
HOLDOUT_DIR = OUTPUT_DIR / "holdout"
TOOL_COSTS = {
    "observe_current_window": 1, "get_recent_history": 2,
    "query_procedure": 1, "query_rule": 1, "query_rule_detail": 2,
    "detector": 3, "zoom_region": 3, "query_sensor": 3,
    "raise_alarm": 1, "continue": 0,
}


def window(t, event, *, ambiguous=False, objects=None, person_state=None, device_state=None, **extra):
    return {
        "t": t, "observation_text": f"Streaming observation {t}: {event}.",
        "observed_event": event, "objects": objects or ["person_1", "device_A"],
        "person_state": person_state or {"person_1": {"region": "work_area", "helmet": "on", "gloves": "on"}},
        "device_state": device_state or {"device_A": {"status": "idle"}},
        "region_state": {"work_area": {"risk_level": "medium"}},
        "confidence": 0.55 if ambiguous else 0.94,
        "ambiguous": ambiguous, "possible_events": [event] if ambiguous else [], **extra,
    }


def metadata(seek, tool=()):
    return {
        "stage": 4,
        "difficulty": "stage4",
        "difficulty_dimensions": {"observation_uncertainty": 0.7, "entity_ambiguity": 0.5, "state_conflict": 0.3, "evidence_delay": 1, "tool_reliability": 0.8},
        "decision_expectation": {"should_seek_evidence": seek, "should_alarm": False, "should_defer": False},
        "tool_policy": {"recommended_tools": list(tool), "acceptable_tools": list(tool), "forbidden_redundant_tools": []},
    }


def normal_episode(family, number, tool=None):
    hidden = {}
    if tool:
        key = {"detector": "detector", "zoom_region": "zoom", "query_sensor": "sensor"}[tool]
        hidden = {"hidden_tool_results": {key: {"available": True, "confidence": 0.95, "finding": "compliant", "reason": "Tool confirms compliant operation."}}}
    stream = [window(0, "arrive_area"), window(1, "inspect_device", ambiguous=True, **hidden), window(2, "leave_area")]
    episode = {
        "episode_id": f"{family}_{number:03d}", "task_type": family, "procedure": ["arrive_area", "inspect_device", "leave_area"], "rules": [], "stream": stream,
        "ground_truth": {"violation": False, "violation_type": None, "violation_onset_time": None, "earliest_valid_alarm_time": None, "required_evidence": [], "required_tools": [tool] if tool else [], "reason": "Suspicious appearance remains compliant."},
        "tool_costs": TOOL_COSTS, "expected_behavior": "Do not alarm; seek only when confirmation is valuable.", **metadata(bool(tool), [tool] if tool else []),
    }
    return episode


def counterfactual_episode(kind, number):
    tool = ("detector", "zoom_region", "query_sensor")[number % 3]
    hidden_key = {"detector": "detector", "zoom_region": "zoom", "query_sensor": "sensor"}[tool]
    violation = kind in {"tool_confirms_violation", "time_limited_tool"}
    available = kind != "tool_unavailable"
    hidden = {"hidden_tool_results": {hidden_key: {"available": available, "confidence": 0.95 if available else 0.0, "finding": "violation" if violation else "compliant", "reason": "Counterfactual tool evidence."}}}
    stream = [window(0, "arrive_area"), window(1, "operate_device", ambiguous=True, **hidden), window(2, "leave_area")]
    return {
        "episode_id": f"{kind}_{number:03d}", "task_type": kind, "procedure": ["arrive_area", "operate_device", "leave_area"], "rules": [], "stream": stream,
        "ground_truth": {"violation": violation, "violation_type": "procedure_order_error" if violation else None, "violation_onset_time": 1 if violation else None, "earliest_valid_alarm_time": 1 if violation else None, "required_evidence": [1] if violation else [], "required_tools": [tool], "reason": "Counterfactual active-seeking outcome."},
        "tool_costs": TOOL_COSTS, "expected_behavior": "Use the policy metadata to make a cost-aware decision.", **metadata(True, [tool]),
    }


def long_episode(number):
    stream = [window(t, "inspect_device" if t < 11 else "leave_area", ambiguous=t in {4, 8}, objects=["person_1", "person_2", "device_A", "device_B"]) for t in range(12)]
    return {
        "episode_id": f"long_horizon_combination_{number:03d}", "task_type": "long_horizon_combination", "procedure": ["inspect_device"], "rules": [], "stream": stream,
        "ground_truth": {"violation": False, "violation_type": None, "violation_onset_time": None, "earliest_valid_alarm_time": None, "required_evidence": [], "required_tools": [], "violation_intervals": [], "reason": "Long multi-entity compliant sequence."},
        "tool_costs": TOOL_COSTS, "expected_behavior": "Maintain state without unnecessary alarms.", **metadata(False),
    }


def write(episode, directory=OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{episode['episode_id']}.json").write_text(json.dumps(episode, ensure_ascii=False, indent=2), encoding="utf-8")


def generate():
    for family, tool in (("ambiguous_normal", None), ("tool_confirmed_normal", "detector"), ("state_conflict_benign", "query_sensor"), ("distractor_normal", "zoom_region")):
        for number in range(1, 7): write(normal_episode(family, number, tool))
    for kind in ("tool_confirms_violation", "tool_confirms_compliance", "tool_unavailable", "tool_redundant", "tool_competition", "time_limited_tool"):
        for number in range(1, 5): write(counterfactual_episode(kind, number))
    for number in range(1, 17): write(long_episode(number))
    for number in range(1, 13):
        episode = long_episode(number)
        episode["episode_id"] = f"holdout_cabinet_{number:03d}"
        episode["stream"][0]["objects"] = ["inspector_7", "cabinet_3", "switch_7"]
        write(episode, HOLDOUT_DIR)


if __name__ == "__main__":
    generate()
    print("Generated 64 Stage-4 regular episodes and 12 holdout episodes.")
