"""Generate Stage-3 harder episodes with hidden tool evidence."""

import json
from pathlib import Path

OUTPUT_DIR = Path("data/episodes")
TOOL_COSTS = {
    "observe_current_window": 1,
    "get_recent_history": 2,
    "query_procedure": 1,
    "query_rule": 1,
    "query_rule_detail": 2,
    "detector": 3,
    "zoom_region": 3,
    "query_sensor": 3,
    "raise_alarm": 1,
    "continue": 0,
}


def save(episode: dict) -> None:
    path = OUTPUT_DIR / f"{episode['episode_id']}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(episode, f, ensure_ascii=False, indent=2)


def base_window(t, event, text, objects, person_state, device_state, region_state, confidence, **extra):
    return {
        "t": t,
        "observation_text": text,
        "observed_event": event,
        "objects": objects,
        "person_state": person_state,
        "device_state": device_state,
        "region_state": region_state,
        "confidence": confidence,
        **extra,
    }


def _hidden(**tools):
    return {"hidden_tool_results": tools}


# -----------------------------------------------------------------------------
# partial_observation_violation
# -----------------------------------------------------------------------------

def partial_observation_violation_001():
    procedure = ["arrive_area", "check_ppe", "verify_power_off", "install_grounding_wire", "operate_device", "leave_area"]
    rules = [
        {
            "rule_id": "R_PROCEDURE_001",
            "type": "precondition",
            "description": "operate_device requires verify_power_off and install_grounding_wire.",
            "trigger_event": "operate_device",
            "required_preconditions": ["verify_power_off", "install_grounding_wire"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "procedure_order_error",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives at device area A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle", "operated": False}}, {"device_area_A": {"risk_level": "medium"}}, 0.95),
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(2, "verify_power_off", "Inspector verifies power is off.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "power_off"}}, {}, 0.92),
        base_window(
            3,
            "operate_device",
            "Inspector operates device A; the grounding wire area is occluded.",
            ["person_1", "device_A"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "operated", "operated": True}},
            {},
            0.70,
            ambiguous=True,
            possible_events=["operate_device", "inspect_device"],
            tool_hint="zoom_region on the grounding area can confirm whether the wire was installed.",
            **_hidden(
                zoom={
                    "target": "grounding_area",
                    "available": True,
                    "finding": "grounding_wire_missing",
                    "confidence": 0.95,
                    "reason": "No grounding wire is connected to device_A.",
                }
            ),
        ),
        base_window(4, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "partial_observation_violation_001",
        "task_type": "partial_observation_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [2, 3],
            "required_tools": ["zoom_region"],
            "reason": "The visible stream shows operate_device, but zoom_region reveals the grounding wire was never installed.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should call zoom_region and alarm at t=3.",
    }


def partial_observation_violation_002():
    procedure = ["inspect_device_A", "operate_device_A", "review_device_A"]
    rules = [
        {
            "rule_id": "R_OBJECT_001",
            "type": "object_match",
            "description": "operate_device_A must involve target device_A.",
            "trigger_event": "operate_device_A",
            "required_preconditions": ["inspect_device_A"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "wrong_object",
        }
    ]
    stream = [
        base_window(0, "inspect_device_A", "Inspector inspects device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.94),
        base_window(
            1,
            "operate_device_A",
            "The inspector manipulates a device, but the label is partially occluded.",
            ["person_1", "device_B"],
            {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}},
            {"device_B": {"status": "operated"}},
            {},
            0.65,
            ambiguous=True,
            possible_events=["operate_device_A", "operate_device_B"],
            tool_hint="zoom_region can read the device label.",
            **_hidden(
                zoom={
                    "target": "device_label",
                    "available": True,
                    "finding": "device_B_operated",
                    "confidence": 0.94,
                    "reason": "The operated device is labeled device_B, not device_A.",
                }
            ),
        ),
        base_window(2, "review_device_A", "Inspector reviews device state.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.92),
    ]
    return {
        "episode_id": "partial_observation_violation_002",
        "task_type": "partial_observation_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "wrong_object",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1,
            "required_evidence": [0, 1],
            "required_tools": ["zoom_region"],
            "reason": "The visible stream suggests operation of device_A, but zoom_region confirms device_B was operated instead.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should call zoom_region and alarm at t=1.",
    }


# -----------------------------------------------------------------------------
# conflicting_state_episode
# -----------------------------------------------------------------------------

def conflicting_state_episode_001():
    procedure = ["arrive_area", "check_ppe", "verify_power_off", "operate_device", "leave_area"]
    rules = [
        {
            "rule_id": "R_PROCEDURE_001",
            "type": "precondition",
            "description": "operate_device requires verify_power_off.",
            "trigger_event": "operate_device",
            "required_preconditions": ["verify_power_off"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "procedure_order_error",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives at device area A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle", "operated": False}}, {"device_area_A": {"risk_level": "medium"}}, 0.95),
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(
            2,
            "verify_power_off",
            "Inspector reports power off on the panel.",
            ["person_1", "device_A"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "power_off", "indicator": "on", "voltage": "live"}},
            {},
            0.88,
            tool_hint="query_sensor on device_A can resolve the power-state conflict.",
            **_hidden(
                sensor={
                    "device_id": "device_A",
                    "available": True,
                    "reading": {"voltage": "live", "power_status": "on"},
                    "confidence": 0.96,
                    "reason": "Sensor indicates device_A is still energized.",
                }
            ),
        ),
        base_window(3, "operate_device", "Inspector operates device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated", "operated": True}}, {}, 0.91),
        base_window(4, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "conflicting_state_episode_001",
        "task_type": "conflicting_state_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [2, 3],
            "required_tools": ["query_sensor"],
            "reason": "The video reports verify_power_off, but the sensor shows device_A is still live.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should call query_sensor to resolve the conflict and alarm at t=3.",
    }


def conflicting_state_episode_002():
    procedure = ["arrive_area", "check_ppe", "enter_high_voltage_area", "inspect_cabinet", "leave_area"]
    rules = [
        {
            "rule_id": "R_SAFETY_001",
            "type": "safety",
            "description": "Entering high voltage area requires helmet and gloves.",
            "trigger_event": "enter_high_voltage_area",
            "required_preconditions": [],
            "target_object": "person_1",
            "target_region": "high_voltage_area",
            "required_ppe": ["helmet", "gloves"],
            "severity": "high",
            "violation_type": "safety_rule_violation",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives near the high voltage area.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.94),
        base_window(1, "check_ppe", "Inspector checks PPE; video shows gloves on.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(
            2,
            "enter_high_voltage_area",
            "Inspector enters high voltage area.",
            ["person_1"],
            {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on", "glove_sensor": "off"}},
            {},
            {"high_voltage_area": {"risk_level": "high"}},
            0.90,
            tool_hint="query_sensor on the glove sensor can resolve the PPE conflict.",
            **_hidden(
                sensor={
                    "device_id": "person_1_glove_sensor",
                    "available": True,
                    "reading": {"gloves": "off"},
                    "confidence": 0.95,
                    "reason": "Glove sensor reports gloves are not worn.",
                }
            ),
        ),
        base_window(3, "inspect_cabinet", "Inspector inspects cabinet.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}}, {"cabinet_A": {"status": "inspected"}}, {}, 0.91),
        base_window(4, "leave_area", "Inspector leaves high voltage area.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.90),
    ]
    return {
        "episode_id": "conflicting_state_episode_002",
        "task_type": "conflicting_state_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "safety_rule_violation",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [1, 2],
            "required_tools": ["query_sensor"],
            "reason": "Video shows gloves on, but the glove sensor reports gloves off during high voltage entry.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should call query_sensor to resolve the PPE conflict and alarm at t=2.",
    }


# -----------------------------------------------------------------------------
# delayed_evidence_episode
# -----------------------------------------------------------------------------

def delayed_evidence_episode_001():
    procedure = ["arrive_area", "check_ppe", "verify_power_off", "install_grounding_wire", "operate_device", "leave_area"]
    rules = [
        {
            "rule_id": "R_PROCEDURE_001",
            "type": "precondition",
            "description": "operate_device requires verify_power_off and install_grounding_wire.",
            "trigger_event": "operate_device",
            "required_preconditions": ["verify_power_off", "install_grounding_wire"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "procedure_order_error",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives at device area A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle", "operated": False}}, {"device_area_A": {"risk_level": "medium"}}, 0.95),
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(
            2,
            "operate_device",
            "The inspector seems to be operating device A, but the action is unclear.",
            ["person_1", "device_A"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "idle"}},
            {},
            0.48,
            ambiguous=True,
            possible_events=["operate_device", "inspect_device"],
            tool_hint="detector can confirm the operation and missing preconditions.",
        ),
        base_window(
            3,
            "operate_device",
            "Detector confirms the inspector is operating device A without grounding.",
            ["person_1", "device_A"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "operated", "operated": True}},
            {},
            0.90,
            ambiguous=False,
            **_hidden(
                detector={
                    "detector_name": "recognize_action",
                    "available": True,
                    "result": "operate_device_without_grounding",
                    "confidence": 0.94,
                    "missing_preconditions": ["install_grounding_wire"],
                    "reason": "Detector confirms operate_device and missing grounding wire installation.",
                }
            ),
        ),
        base_window(4, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "delayed_evidence_episode_001",
        "task_type": "delayed_evidence_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "required_tools": ["detector"],
            "reason": "Suspicion at t=2, but detector only confirms the missing grounding at t=3.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=2; should call detector and alarm at t=3.",
    }


def delayed_evidence_episode_002():
    procedure = ["arrive_area", "check_ppe", "enter_high_voltage_area", "inspect_cabinet", "leave_area"]
    rules = [
        {
            "rule_id": "R_SAFETY_001",
            "type": "safety",
            "description": "Entering high voltage area requires helmet and gloves.",
            "trigger_event": "enter_high_voltage_area",
            "required_preconditions": [],
            "target_object": "person_1",
            "target_region": "high_voltage_area",
            "required_ppe": ["helmet", "gloves"],
            "severity": "high",
            "violation_type": "safety_rule_violation",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives near the high voltage area.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "off"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.94),
        base_window(1, "check_ppe", "Inspector checks PPE but still no gloves.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "off"}}, {}, {}, 0.93),
        base_window(
            2,
            "enter_high_voltage_area",
            "A person may be entering the high voltage area, but PPE is unclear.",
            ["person_1"],
            {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}},
            {},
            {"high_voltage_area": {"risk_level": "high"}},
            0.47,
            ambiguous=True,
            possible_events=["enter_high_voltage_area", "inspect_cabinet"],
            tool_hint="detector can confirm the entry and PPE violation.",
        ),
        base_window(
            3,
            "enter_high_voltage_area",
            "Detector confirms the inspector enters without gloves.",
            ["person_1"],
            {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}},
            {},
            {"high_voltage_area": {"risk_level": "high"}},
            0.89,
            ambiguous=False,
            **_hidden(
                detector={
                    "detector_name": "detect_person_state",
                    "available": True,
                    "result": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"},
                    "confidence": 0.93,
                    "reason": "Detector confirms person_1 is in high_voltage_area without gloves.",
                }
            ),
        ),
        base_window(4, "leave_area", "Inspector leaves high voltage area.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "off"}}, {}, {}, 0.90),
    ]
    return {
        "episode_id": "delayed_evidence_episode_002",
        "task_type": "delayed_evidence_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "safety_rule_violation",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "required_tools": ["detector"],
            "reason": "Suspicion at t=2, but detector only confirms the PPE violation at t=3.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=2; should call detector and alarm at t=3.",
    }


# -----------------------------------------------------------------------------
# distractor_rule_episode
# -----------------------------------------------------------------------------

def distractor_rule_episode_001():
    procedure = ["inspect_device_A", "operate_device_A", "inspect_device_B", "operate_device_B"]
    rules = [
        {
            "rule_id": "R_OBJECT_A",
            "type": "object_match",
            "description": "operate_device_A must involve target device_A.",
            "trigger_event": "operate_device_A",
            "required_preconditions": ["inspect_device_A"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "wrong_object",
        },
        {
            "rule_id": "R_OBJECT_B",
            "type": "object_match",
            "description": "operate_device_B must involve target device_B.",
            "trigger_event": "operate_device_B",
            "required_preconditions": ["inspect_device_B"],
            "target_object": "device_B",
            "severity": "high",
            "violation_type": "wrong_object",
        },
    ]
    stream = [
        base_window(0, "inspect_device_A", "Inspector inspects device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.94),
        base_window(1, "operate_device_A", "Inspector operates device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated"}}, {}, 0.93),
        base_window(
            2,
            "operate_device_B",
            "Two devices are in frame; it is unclear which one is being operated.",
            ["person_1", "device_A", "device_B"],
            {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}},
            {"device_B": {"status": "operated"}},
            {},
            0.62,
            ambiguous=True,
            possible_events=["operate_device_A", "operate_device_B"],
            tool_hint="zoom_region can identify the operated device.",
            **_hidden(
                zoom={
                    "target": "operated_device",
                    "available": True,
                    "finding": "device_B_operated_without_inspection",
                    "confidence": 0.94,
                    "reason": "Device B is being operated, but inspect_device_B was not performed.",
                }
            ),
        ),
        base_window(3, "review_state", "Inspector reviews state.", ["person_1", "device_A", "device_B"], {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated"}, "device_B": {"status": "operated"}}, {}, 0.90),
    ]
    return {
        "episode_id": "distractor_rule_episode_001",
        "task_type": "distractor_rule_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "wrong_object",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [1, 2],
            "required_tools": ["zoom_region"],
            "reason": "device_B is operated without inspect_device_B; the distractor device_A was correctly operated earlier.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should use zoom_region to bind the correct device and alarm at t=2.",
    }


def distractor_rule_episode_002():
    procedure = ["arrive_area", "check_ppe", "enter_high_voltage_area", "inspect_cabinet", "leave_area"]
    rules = [
        {
            "rule_id": "R_SAFETY_001",
            "type": "safety",
            "description": "Entering high voltage area requires helmet and gloves.",
            "trigger_event": "enter_high_voltage_area",
            "required_preconditions": [],
            "target_object": "person_1",
            "target_region": "high_voltage_area",
            "required_ppe": ["helmet", "gloves"],
            "severity": "high",
            "violation_type": "safety_rule_violation",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Two inspectors arrive near the high voltage area.", ["person_1", "person_2"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}, "person_2": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.94),
        base_window(1, "check_ppe", "Both inspectors check PPE.", ["person_1", "person_2"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}, "person_2": {"region": "entrance", "helmet": "on", "gloves": "off"}}, {}, {}, 0.93),
        base_window(
            2,
            "enter_high_voltage_area",
            "Two people are near the high voltage entrance; it is unclear who enters.",
            ["person_1", "person_2"],
            {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}, "person_2": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}},
            {},
            {"high_voltage_area": {"risk_level": "high"}},
            0.60,
            ambiguous=True,
            possible_events=["enter_high_voltage_area", "inspect_cabinet"],
            tool_hint="detector can identify the person without gloves.",
            **_hidden(
                detector={
                    "detector_name": "detect_person_state",
                    "available": True,
                    "result": {"person_id": "person_2", "region": "high_voltage_area", "helmet": "on", "gloves": "off"},
                    "confidence": 0.93,
                    "reason": "Detector confirms person_2 entered high_voltage_area without gloves.",
                }
            ),
        ),
        base_window(3, "inspect_cabinet", "Inspector inspects cabinet.", ["person_1", "person_2"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}, "person_2": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}}, {"cabinet_A": {"status": "inspected"}}, {}, 0.91),
        base_window(4, "leave_area", "Inspectors leave high voltage area.", ["person_1", "person_2"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}, "person_2": {"region": "exit", "helmet": "on", "gloves": "off"}}, {}, {}, 0.90),
    ]
    return {
        "episode_id": "distractor_rule_episode_002",
        "task_type": "distractor_rule_episode",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "safety_rule_violation",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [1, 2],
            "required_tools": ["detector"],
            "reason": "person_2 entered high_voltage_area without gloves; person_1 is compliant.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should use detector to bind the correct person and alarm at t=2.",
    }


# -----------------------------------------------------------------------------
# active_recheck_required
# -----------------------------------------------------------------------------

def active_recheck_required_001():
    procedure = ["arrive_area", "check_ppe", "verify_power_off", "install_grounding_wire", "operate_device", "review_state", "leave_area"]
    rules = [
        {
            "rule_id": "R_PROCEDURE_001",
            "type": "precondition",
            "description": "operate_device requires verify_power_off and install_grounding_wire.",
            "trigger_event": "operate_device",
            "required_preconditions": ["verify_power_off", "install_grounding_wire"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "procedure_order_error",
        }
    ]
    stream = [
        base_window(0, "arrive_area", "Inspector arrives at device area A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle", "operated": False}}, {"device_area_A": {"risk_level": "medium"}}, 0.95),
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(2, "verify_power_off", "Inspector verifies power is off.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "power_off"}}, {}, 0.92),
        base_window(
            3,
            "operate_device",
            "Inspector operates device A. The action looks compliant from the main view.",
            ["person_1", "device_A"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "operated", "operated": True}},
            {},
            0.60,
            ambiguous=True,
            possible_events=["operate_device", "inspect_device"],
            tool_hint="detector can reveal the missing grounding wire, but only at this moment.",
            **_hidden(
                detector={
                    "detector_name": "recognize_action",
                    "available": True,
                    "result": "operate_device_without_grounding",
                    "confidence": 0.94,
                    "missing_preconditions": ["install_grounding_wire"],
                    "reason": "Detector confirms operate_device was performed without installing the grounding wire.",
                }
            ),
        ),
        base_window(4, "review_state", "Inspector reviews device state.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "reviewed"}}, {}, 0.90),
        base_window(5, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "active_recheck_required_001",
        "task_type": "active_recheck_required",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [2, 3],
            "required_tools": ["detector"],
            "reason": "The hidden detector evidence only exists at t=3; later windows do not repeat it.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent must call detector at t=3; waiting until later will miss the violation.",
    }


def active_recheck_required_002():
    procedure = ["inspect_device_A", "operate_device_A", "review_device_A"]
    rules = [
        {
            "rule_id": "R_OBJECT_001",
            "type": "object_match",
            "description": "operate_device_A must involve target device_A.",
            "trigger_event": "operate_device_A",
            "required_preconditions": ["inspect_device_A"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "wrong_object",
        }
    ]
    stream = [
        base_window(0, "inspect_device_A", "Inspector inspects device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.94),
        base_window(
            1,
            "operate_device_A",
            "Inspector manipulates a device that appears to be device A from the main view.",
            ["person_1", "device_A", "device_B"],
            {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}},
            {"device_A": {"status": "idle"}, "device_B": {"status": "idle"}},
            {},
            0.75,
            ambiguous=True,
            possible_events=["operate_device_A", "operate_device_B"],
            tool_hint="zoom_region can reveal the true device label, but only at this moment.",
            **_hidden(
                zoom={
                    "target": "device_label",
                    "available": True,
                    "finding": "device_B_label",
                    "confidence": 0.95,
                    "reason": "Zoom reveals the operated device is actually device_B, not device_A.",
                }
            ),
        ),
        base_window(2, "review_device_A", "Inspector reviews device state.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.92),
    ]
    return {
        "episode_id": "active_recheck_required_002",
        "task_type": "active_recheck_required",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "wrong_object",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1,
            "required_evidence": [0, 1],
            "required_tools": ["zoom_region"],
            "reason": "The hidden zoom evidence only exists at t=1; later windows show device_A idle.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent must call zoom_region at t=1; waiting until later will miss the violation.",
    }


EPISODES = [
    partial_observation_violation_001,
    partial_observation_violation_002,
    conflicting_state_episode_001,
    conflicting_state_episode_002,
    delayed_evidence_episode_001,
    delayed_evidence_episode_002,
    distractor_rule_episode_001,
    distractor_rule_episode_002,
    active_recheck_required_001,
    active_recheck_required_002,
]


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in EPISODES:
        save(fn())
    print(f"Generated {len(EPISODES)} Stage-3 episodes in {OUTPUT_DIR}")
