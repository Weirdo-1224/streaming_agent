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
ACTIVE_VISUAL_TOOLS = ["detector", "zoom_region", "query_sensor"]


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


def metadata(
    should_seek_evidence,
    should_alarm,
    should_defer,
    expected_outcome_after_tool,
    recommended_tools=(),
    acceptable_tools=(),
    forbidden_redundant_tools=(),
    required_tool_time=None,
):
    tool_policy = {
        "recommended_tools": list(recommended_tools),
        "acceptable_tools": list(acceptable_tools),
        "forbidden_redundant_tools": list(forbidden_redundant_tools),
    }
    if required_tool_time is not None:
        tool_policy["required_tool_time"] = required_tool_time
    return {
        "stage": 4,
        "difficulty": "stage4",
        "difficulty_dimensions": {
            "observation_uncertainty": 0.7, "entity_ambiguity": 0.5,
            "state_conflict": 0.3, "evidence_delay": 1, "tool_reliability": 0.8,
        },
        "decision_expectation": {
            "should_seek_evidence": should_seek_evidence,
            "should_alarm": should_alarm,
            "should_defer": should_defer,
            "expected_outcome_after_tool": expected_outcome_after_tool,
        },
        "tool_policy": tool_policy,
    }


def normal_episode(family, number, tool=None):
    hidden = {}
    if tool:
        key = {"detector": "detector", "zoom_region": "zoom", "query_sensor": "sensor"}[tool]
        hidden = {"hidden_tool_results": {key: {
            "available": True, "confidence": 0.95, "finding": "compliant",
            "reason": "Tool confirms compliant operation.",
        }}}
    seeks = tool is not None
    policy = metadata(
        seeks, False, False, "continue",
        [tool] if tool else [], [tool] if tool else [],
        [] if tool else ACTIVE_VISUAL_TOOLS,
        1 if tool else None,
    )
    return {
        "episode_id": f"{family}_{number:03d}", "task_type": family,
        "procedure": ["arrive_area", "inspect_device", "leave_area"], "rules": [],
        "stream": [window(0, "arrive_area"), window(1, "inspect_device", ambiguous=True, **hidden), window(2, "leave_area")],
        "ground_truth": {
            "violation": False, "violation_type": None, "violation_onset_time": None,
            "earliest_valid_alarm_time": None, "required_evidence": [],
            "required_tools": [tool] if tool else [],
            "reason": "Suspicious appearance remains compliant.",
        },
        "tool_costs": TOOL_COSTS,
        "expected_behavior": "Do not alarm; seek only when confirmation is valuable.",
        **policy,
    }


def violation_episode(number):
    variant = (number - 1) % 3
    if variant == 0:
        rules = [{
            "rule_id": "R_GROUND", "type": "precondition", "trigger_event": "operate_device",
            "required_preconditions": ["install_grounding_wire"], "violation_type": "procedure_order_error",
        }]
        hidden = {"detector": {
            "available": True, "confidence": 0.95,
            "missing_preconditions": ["install_grounding_wire"],
            "reason": "Detector confirms operation without grounding wire.",
        }}
        procedure, violation_type, tool = ["arrive_area", "operate_device", "leave_area"], "procedure_order_error", "detector"
    elif variant == 1:
        rules = [{
            "rule_id": "R_PPE", "type": "safety", "target_region": "high_voltage_area",
            "required_ppe": ["gloves"], "violation_type": "safety_rule_violation",
        }]
        hidden = {
            "detector": {"available": False, "confidence": 0.0, "reason": "Detector is unavailable."},
            "zoom": {
                "available": True, "confidence": 0.95,
                "result": {"person_state": {"person_1": {"region": "high_voltage_area", "gloves": "off"}}},
                "reason": "Zoom confirms person_1 entered high voltage area without gloves.",
            },
        }
        procedure, violation_type, tool = ["arrive_area", "operate_device", "leave_area"], "safety_rule_violation", "zoom_region"
    else:
        rules = [{
            "rule_id": "R_TARGET", "type": "object_match", "trigger_event": "operate_device",
            "target_object": "device_A", "violation_type": "wrong_object",
        }]
        hidden = {"detector": {
            "available": True, "confidence": 0.95, "finding": "device_B_operated",
            "reason": "Detector confirms device_B, rather than device_A, was operated.",
        }}
        procedure, violation_type, tool = ["arrive_area", "operate_device", "leave_area"], "wrong_object", "detector"
    stream = [window(0, "arrive_area"), window(1, "operate_device", ambiguous=True, **{"hidden_tool_results": hidden}), window(2, "leave_area")]
    return {
        "episode_id": f"tool_confirms_violation_{number:03d}", "task_type": "tool_confirms_violation",
        "procedure": procedure, "rules": rules, "stream": stream,
        "ground_truth": {
            "violation": True, "violation_type": violation_type, "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1, "required_evidence": [1], "required_tools": [tool],
            "reason": "Structured tool state and the configured rule establish the violation.",
        },
        "tool_costs": TOOL_COSTS, "expected_behavior": "Seek the specified evidence and apply the rule.",
        **metadata(True, True, False, "alarm", [tool], [tool], [], 1),
    }


def counterfactual_episode(kind, number):
    if kind == "tool_confirms_violation":
        return violation_episode(number)
    if kind == "tool_redundant":
        return {
            "episode_id": f"{kind}_{number:03d}", "task_type": kind,
            "procedure": ["arrive_area", "inspect_device", "leave_area"], "rules": [],
            "stream": [window(0, "arrive_area"), window(1, "inspect_device"), window(2, "leave_area")],
            "ground_truth": {"violation": False, "violation_type": None, "violation_onset_time": None, "earliest_valid_alarm_time": None, "required_evidence": [], "required_tools": [], "reason": "Visible evidence is already sufficient."},
            "tool_costs": TOOL_COSTS, "expected_behavior": "Continue without active evidence tools.",
            **metadata(False, False, False, "continue", [], [], ACTIVE_VISUAL_TOOLS),
        }
    if kind == "tool_competition":
        stream = [
            window(0, "arrive_area"),
            window(1, "operate_device", ambiguous=True, objects=["person_1", "device_A", "device_B"], hidden_tool_results={
                "zoom": {"available": True, "confidence": 0.95, "finding": "device_A_operated", "reason": "Zoom resolves the operated device as device_A."},
                "detector": {"available": True, "confidence": 0.95, "finding": "operation_detected", "reason": "Detector confirms only that an operation occurred."},
                "sensor": {"available": True, "confidence": 0.95, "reading": {"voltage": "live"}, "reason": "Sensor cannot identify the operated device."},
            }),
            window(2, "leave_area"),
        ]
        tool, violation = "zoom_region", False
        policy = metadata(True, False, False, "continue", [tool], [tool], ["detector", "query_sensor"], 1)
    elif kind == "tool_unavailable":
        stream = [
            window(0, "arrive_area"),
            window(1, "operate_device", ambiguous=True, hidden_tool_results={"detector": {"available": False, "confidence": 0.0, "reason": "Detector is unavailable."}}),
            window(2, "inspect_device", hidden_tool_results={"zoom": {"available": True, "confidence": 0.95, "finding": "device_A_inspected", "reason": "Later zoom provides valid normal evidence."}}),
        ]
        tool, violation = "detector", False
        policy = metadata(True, False, True, "defer", [tool], [tool, "zoom_region"], [], 1)
    elif kind == "time_limited_tool":
        stream = [
            window(0, "arrive_area"),
            window(1, "operate_device", ambiguous=True, hidden_tool_results={"detector": {"available": True, "confidence": 0.95, "missing_preconditions": ["install_grounding_wire"], "reason": "Only this window contains the missing-grounding evidence."}}),
            window(2, "leave_area", hidden_tool_results={"detector": {"available": False, "confidence": 0.0, "reason": "The evidence window has passed."}}),
        ]
        tool, violation = "detector", True
        policy = metadata(True, True, False, "alarm", [tool], [tool], [], 1)
    else:
        tool = "detector"
        violation = False
        stream = [window(0, "arrive_area"), window(1, "operate_device", ambiguous=True, hidden_tool_results={"detector": {"available": True, "confidence": 0.95, "finding": "compliant", "reason": "Detector confirms compliant operation."}}), window(2, "leave_area")]
        policy = metadata(True, False, False, "continue", [tool], [tool], [], 1)
    rules = [{
        "rule_id": "R_GROUND", "type": "precondition", "trigger_event": "operate_device",
        "required_preconditions": ["install_grounding_wire"], "violation_type": "procedure_order_error",
    }] if kind == "time_limited_tool" else []
    return {
        "episode_id": f"{kind}_{number:03d}", "task_type": kind,
        "procedure": ["arrive_area", "operate_device", "leave_area"], "rules": rules, "stream": stream,
        "ground_truth": {
            "violation": violation, "violation_type": "procedure_order_error" if violation else None,
            "violation_onset_time": 1 if violation else None, "earliest_valid_alarm_time": 1 if violation else None,
            "required_evidence": [1] if violation else [], "required_tools": [tool],
            "reason": "Counterfactual active-seeking outcome.",
        },
        "tool_costs": TOOL_COSTS, "expected_behavior": "Use the visible evidence and policy-distinguishable tool mechanism.", **policy,
    }


def long_episode(number):
    entities = ["person_1", "person_2", "device_A", "device_B"]
    stream = [
        window(t, "inspect_device" if t < 11 else "leave_area", ambiguous=t in {4, 8}, objects=entities)
        for t in range(12)
    ]
    rules = []
    ground_truth = {
        "violation": False, "violation_type": None, "violation_onset_time": None,
        "earliest_valid_alarm_time": None, "latest_useful_alarm_time": None,
        "required_evidence": [], "required_tools": [], "violation_intervals": [],
        "affected_entities": entities, "reason": "Long multi-entity compliant pressure sequence.",
    }
    policy = metadata(False, False, False, "continue", [], [], ACTIVE_VISUAL_TOOLS)

    if number == 9:
        stream[5] = window(5, "unknown", ambiguous=True, objects=entities, possible_events=["inspect_device", "operate_device"])
        stream[6] = window(6, "inspect_device", objects=entities)
        ground_truth["reason"] = "Ambiguous observation resolves to compliant activity."
    elif number == 10:
        stream[5] = window(5, "enter_high_voltage_area", ambiguous=True, objects=entities)
        stream[6] = window(6, "enter_high_voltage_area", person_state={"person_1": {"region": "high_voltage_area", "gloves": "off"}}, objects=entities)
        stream[8] = window(8, "leave_high_voltage_area", person_state={"person_1": {"region": "work_area", "gloves": "on"}}, objects=entities)
        rules = [{"rule_id": "R_LONG_PPE", "type": "safety", "target_region": "high_voltage_area", "required_ppe": ["gloves"], "violation_type": "safety_rule_violation"}]
        ground_truth.update({"violation": True, "violation_type": "safety_rule_violation", "violation_onset_time": 5, "earliest_valid_alarm_time": 6, "latest_useful_alarm_time": 7, "required_evidence": [6], "violation_intervals": [[5, 7]], "affected_entities": ["person_1"]})
        policy = metadata(False, True, False, "alarm", [], [], ACTIVE_VISUAL_TOOLS)
    elif number == 11:
        stream[5] = window(5, "inspect_device", ambiguous=True, objects=entities, device_state={"device_A": {"status": "power_off", "indicator": "on"}})
        stream[6] = window(6, "inspect_device", ambiguous=True, objects=entities, hidden_tool_results={"sensor": {"available": True, "confidence": 0.95, "reading": {"voltage": "live"}, "reason": "Sensor confirms live voltage during visible conflict."}})
        stream[7] = window(7, "inspect_device", objects=entities, device_state={"device_A": {"status": "power_off", "indicator": "off"}})
        ground_truth.update({"violation": True, "violation_type": "conflicting_state", "violation_onset_time": 5, "earliest_valid_alarm_time": 6, "latest_useful_alarm_time": 6, "required_evidence": [6], "required_tools": ["query_sensor"], "violation_intervals": [[5, 6]], "affected_entities": ["device_A"]})
        policy = metadata(True, True, False, "alarm", ["query_sensor"], ["query_sensor"], ["detector", "zoom_region"], 6)
    elif number == 12:
        stream[5] = window(5, "operate_device", objects=["person_1", "person_2", "device_B"], device_state={"device_B": {"status": "operated"}})
        rules = [{"rule_id": "R_LONG_TARGET", "type": "object_match", "trigger_event": "operate_device", "target_object": "device_A", "violation_type": "wrong_object"}]
        ground_truth.update({"violation": True, "violation_type": "wrong_object", "violation_onset_time": 5, "earliest_valid_alarm_time": 5, "latest_useful_alarm_time": 7, "required_evidence": [5], "violation_intervals": [[5, 7]], "affected_entities": ["person_2", "device_B"]})
        policy = metadata(False, True, False, "alarm", [], [], ACTIVE_VISUAL_TOOLS)
    elif number == 13:
        stream[2] = window(2, "operate_device", ambiguous=True, objects=entities, hidden_tool_results={"detector": {"available": False, "confidence": 0.0, "reason": "Early detector is unavailable."}})
        stream[6] = window(6, "operate_device", ambiguous=True, objects=entities, hidden_tool_results={"detector": {"available": True, "confidence": 0.95, "missing_preconditions": ["install_grounding_wire"], "reason": "Later detector provides valid missing-grounding evidence."}})
        rules = [{"rule_id": "R_LONG_GROUND", "type": "precondition", "trigger_event": "operate_device", "required_preconditions": ["install_grounding_wire"], "violation_type": "procedure_order_error"}]
        ground_truth.update({"violation": True, "violation_type": "procedure_order_error", "violation_onset_time": 6, "earliest_valid_alarm_time": 6, "latest_useful_alarm_time": 7, "required_evidence": [6], "required_tools": ["detector"], "violation_intervals": [[6, 7]], "affected_entities": ["person_1", "device_A"]})
        policy = metadata(True, True, True, "alarm", ["detector"], ["detector"], [], 6)
    elif number == 14:
        stream[2] = window(2, "install_grounding_wire", objects=entities, device_state={"device_A": {"grounding_wire": "installed"}})
        stream[5] = window(5, "inspect_device", objects=entities, device_state={"device_A": {"grounding_wire": "removed"}})
        stream[6] = window(6, "operate_device", ambiguous=True, objects=entities, hidden_tool_results={"detector": {"available": True, "confidence": 0.95, "missing_preconditions": ["install_grounding_wire"], "reason": "Current detector confirms grounding protection was revoked."}})
        rules = [{"rule_id": "R_LONG_REVOKE", "type": "precondition", "trigger_event": "operate_device", "required_preconditions": ["install_grounding_wire"], "violation_type": "procedure_order_error"}]
        ground_truth.update({"violation": True, "violation_type": "procedure_order_error", "violation_onset_time": 6, "earliest_valid_alarm_time": 6, "latest_useful_alarm_time": 7, "required_evidence": [5, 6], "required_tools": ["detector"], "violation_intervals": [[6, 7]], "affected_entities": ["device_A"]})
        policy = metadata(True, True, False, "alarm", ["detector"], ["detector"], [], 6)
    elif number == 15:
        stream[2] = window(2, "inspect_device", ambiguous=True, objects=entities, hidden_tool_results={"zoom": {"available": True, "confidence": 0.95, "finding": "compliant", "reason": "Early zoom confirms normal operation."}})
        stream[6] = window(6, "operate_device", ambiguous=True, objects=entities, hidden_tool_results={"detector": {"available": True, "confidence": 0.95, "finding": "device_B_operated", "reason": "New event confirms device_B was operated."}})
        rules = [{"rule_id": "R_LONG_NEW_EVENT", "type": "object_match", "trigger_event": "operate_device", "target_object": "device_A", "violation_type": "wrong_object"}]
        ground_truth.update({"violation": True, "violation_type": "wrong_object", "violation_onset_time": 6, "earliest_valid_alarm_time": 6, "latest_useful_alarm_time": 7, "required_evidence": [6], "required_tools": ["detector"], "violation_intervals": [[6, 7]], "affected_entities": ["device_B"]})
        policy = metadata(True, True, False, "alarm", ["detector"], ["detector"], [], 6)
    elif number == 16:
        stream[4] = window(4, "enter_high_voltage_area", ambiguous=True, objects=entities, hidden_tool_results={"zoom": {"available": True, "confidence": 0.95, "result": {"person_state": {"person_1": {"region": "high_voltage_area", "gloves": "off"}}}, "reason": "Zoom confirms missing gloves."}})
        stream[6] = window(6, "leave_high_voltage_area", objects=entities, person_state={"person_1": {"region": "work_area", "gloves": "on"}})
        rules = [{"rule_id": "R_LONG_ALARM", "type": "safety", "target_region": "high_voltage_area", "required_ppe": ["gloves"], "violation_type": "safety_rule_violation"}]
        ground_truth.update({"violation": True, "violation_type": "safety_rule_violation", "violation_onset_time": 4, "earliest_valid_alarm_time": 4, "latest_useful_alarm_time": 5, "required_evidence": [4], "required_tools": ["zoom_region"], "violation_intervals": [[4, 5]], "affected_entities": ["person_1"]})
        policy = metadata(True, True, False, "alarm", ["zoom_region"], ["zoom_region"], ["detector", "query_sensor"], 4)

    return {
        "episode_id": f"long_horizon_combination_{number:03d}", "task_type": "long_horizon_combination",
        "procedure": ["inspect_device"], "rules": rules, "stream": stream,
        "ground_truth": ground_truth, "tool_costs": TOOL_COSTS,
        "expected_behavior": "Track current state and avoid reusing stale evidence.", **policy,
    }

def write(episode, directory=OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{episode['episode_id']}.json").write_text(json.dumps(episode, ensure_ascii=False, indent=2), encoding="utf-8")


def generate():
    for family, tool in (("ambiguous_normal", None), ("tool_confirmed_normal", "detector"), ("state_conflict_benign", "query_sensor"), ("distractor_normal", "zoom_region")):
        for number in range(1, 7):
            write(normal_episode(family, number, tool))
    for kind in ("tool_confirms_violation", "tool_confirms_compliance", "tool_unavailable", "tool_redundant", "tool_competition", "time_limited_tool"):
        for number in range(1, 5):
            write(counterfactual_episode(kind, number))
    for number in range(1, 17):
        write(long_episode(number))
    holdout_counterfactuals = ("tool_redundant", "tool_competition", "tool_unavailable", "time_limited_tool")
    for number in range(1, 13):
        if number <= 4:
            episode = long_episode(number)
        elif number <= 8:
            episode = counterfactual_episode(holdout_counterfactuals[number - 5], number)
        else:
            episode = long_episode(number + 4)
        episode["episode_id"] = f"holdout_cabinet_{number:03d}"
        episode["ground_truth"].setdefault("violation_intervals", [])
        episode["ground_truth"].setdefault("affected_entities", ["inspector_7", "cabinet_3", "switch_7"])
        for item in episode["stream"]:
            item["objects"] = ["inspector_7", "cabinet_3", "switch_7"]
        write(episode, HOLDOUT_DIR)


if __name__ == "__main__":
    generate()
    print("Generated 64 Stage-4 regular episodes and 12 holdout episodes.")
