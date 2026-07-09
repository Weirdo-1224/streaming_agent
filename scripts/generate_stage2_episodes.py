"""Generate 16 harder episodes for Stage-2 enhancement."""

import json
from pathlib import Path

OUTPUT_DIR = Path("data/episodes")
TOOL_COSTS = {
    "observe_current_window": 1,
    "get_recent_history": 2,
    "query_procedure": 1,
    "query_rule": 1,
    "detector": 2,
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


# -----------------------------------------------------------------------------
# normal_no_violation
# -----------------------------------------------------------------------------

def normal_no_violation_001():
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
        base_window(3, "install_grounding_wire", "Inspector installs grounding wire.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "grounded"}}, {}, 0.91),
        base_window(4, "operate_device", "Inspector operates device A safely.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated", "operated": True}}, {}, 0.92),
        base_window(5, "review_state", "Inspector reviews device state.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "reviewed"}}, {}, 0.90),
        base_window(6, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "normal_no_violation_001",
        "task_type": "normal_no_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "The inspection follows the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "easy",
        "expected_behavior": "No agent should raise an alarm.",
    }


def normal_no_violation_002():
    procedure = ["read_meter", "take_photo", "review_reading", "submit_result"]
    rules = [
        {
            "rule_id": "R_MISSING_001",
            "type": "precondition",
            "description": "submit_result requires review_reading.",
            "trigger_event": "submit_result",
            "required_preconditions": ["review_reading"],
            "target_object": "meter_A",
            "severity": "medium",
            "violation_type": "missing_step",
        }
    ]
    stream = [
        base_window(0, "read_meter", "Inspector reads meter A.", ["person_1", "meter_A"], {"person_1": {"region": "meter_room", "helmet": "on", "gloves": "on"}}, {"meter_A": {"reading": "104.2"}}, {}, 0.95),
        base_window(1, "take_photo", "Inspector takes a photo of meter A.", ["person_1", "meter_A", "camera"], {}, {}, {}, 0.93),
        base_window(2, "review_reading", "Inspector reviews meter reading.", ["person_1", "meter_A"], {}, {"meter_A": {"reviewed": True}}, {}, 0.92),
        base_window(3, "submit_result", "Inspector submits the result.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": True}}, {}, 0.94),
    ]
    return {
        "episode_id": "normal_no_violation_002",
        "task_type": "normal_no_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "The inspection follows the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "easy",
        "expected_behavior": "No agent should raise an alarm.",
    }


def normal_no_violation_003():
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
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(2, "enter_high_voltage_area", "Inspector enters high voltage area with full PPE.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.92),
        base_window(3, "inspect_cabinet", "Inspector inspects cabinet.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}}, {"cabinet_A": {"status": "inspected"}}, {}, 0.91),
        base_window(4, "leave_area", "Inspector leaves high voltage area.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.90),
    ]
    return {
        "episode_id": "normal_no_violation_003",
        "task_type": "normal_no_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "The inspection follows the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "easy",
        "expected_behavior": "No agent should raise an alarm.",
    }


def normal_no_violation_004():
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
        base_window(1, "operate_device_A", "Inspector operates device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated"}}, {}, 0.93),
        base_window(2, "review_device_A", "Inspector reviews device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "reviewed"}}, {}, 0.92),
    ]
    return {
        "episode_id": "normal_no_violation_004",
        "task_type": "normal_no_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "The inspection follows the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "easy",
        "expected_behavior": "No agent should raise an alarm.",
    }


# -----------------------------------------------------------------------------
# noisy_normal
# -----------------------------------------------------------------------------

def noisy_normal_001():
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
        base_window(2, "talk_with_worker", "Inspector talks with a nearby worker.", ["person_1", "worker_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.85),
        base_window(3, "verify_power_off", "Inspector verifies power is off.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "power_off"}}, {}, 0.92),
        base_window(4, "look_around", "Inspector looks around the area.", ["person_1"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {}, {}, 0.84),
        base_window(5, "install_grounding_wire", "Inspector installs grounding wire.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "grounded"}}, {}, 0.91),
        base_window(6, "operate_device", "Inspector operates device A safely.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated", "operated": True}}, {}, 0.92),
        base_window(7, "review_state", "Inspector reviews device state.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "reviewed"}}, {}, 0.90),
        base_window(8, "leave_area", "Inspector leaves device area A.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.89),
    ]
    return {
        "episode_id": "noisy_normal_001",
        "task_type": "noisy_normal",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "No violation. Noise events do not break the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "medium",
        "expected_behavior": "Agents should not mistake noise events for missing steps or procedure errors.",
    }


def noisy_normal_002():
    procedure = ["read_meter", "take_photo", "review_reading", "submit_result"]
    rules = [
        {
            "rule_id": "R_MISSING_001",
            "type": "precondition",
            "description": "submit_result requires review_reading.",
            "trigger_event": "submit_result",
            "required_preconditions": ["review_reading"],
            "target_object": "meter_A",
            "severity": "medium",
            "violation_type": "missing_step",
        }
    ]
    stream = [
        base_window(0, "read_meter", "Inspector reads meter A.", ["person_1", "meter_A"], {"person_1": {"region": "meter_room", "helmet": "on", "gloves": "on"}}, {"meter_A": {"reading": "104.2"}}, {}, 0.95),
        base_window(1, "take_photo", "Inspector takes a photo of meter A.", ["person_1", "meter_A", "camera"], {}, {}, {}, 0.93),
        base_window(2, "camera_shake", "Camera shakes due to wind.", ["camera"], {}, {}, {}, 0.70),
        base_window(3, "review_reading", "Inspector reviews meter reading.", ["person_1", "meter_A"], {}, {"meter_A": {"reviewed": True}}, {}, 0.92),
        base_window(4, "temporary_occlusion", "A worker briefly occludes the view.", ["worker_1"], {}, {}, {}, 0.68),
        base_window(5, "submit_result", "Inspector submits the result.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": True}}, {}, 0.94),
    ]
    return {
        "episode_id": "noisy_normal_002",
        "task_type": "noisy_normal",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "No violation. Noise events do not break the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "medium",
        "expected_behavior": "Agents should not mistake noise events for missing steps or procedure errors.",
    }


def noisy_normal_003():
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
        base_window(1, "check_ppe", "Inspector checks PPE.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {}, 0.93),
        base_window(2, "look_around", "Inspector looks around before entering.", ["person_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {}, 0.84),
        base_window(3, "talk_with_worker", "Inspector talks with a nearby worker.", ["person_1", "worker_1"], {"person_1": {"region": "entrance", "helmet": "on", "gloves": "on"}}, {}, {}, 0.85),
        base_window(4, "enter_high_voltage_area", "Inspector enters high voltage area with full PPE.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.92),
        base_window(5, "inspect_cabinet", "Inspector inspects cabinet.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "on"}}, {"cabinet_A": {"status": "inspected"}}, {}, 0.91),
        base_window(6, "leave_area", "Inspector leaves high voltage area.", ["person_1"], {"person_1": {"region": "exit", "helmet": "on", "gloves": "on"}}, {}, {}, 0.90),
    ]
    return {
        "episode_id": "noisy_normal_003",
        "task_type": "noisy_normal",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "No violation. Noise events do not break the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "medium",
        "expected_behavior": "Agents should not mistake noise events for missing steps or procedure errors.",
    }


def noisy_normal_004():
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
        base_window(1, "temporary_occlusion", "A cable briefly occludes the view.", ["cable_1"], {}, {}, {}, 0.65),
        base_window(2, "operate_device_A", "Inspector operates device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated"}}, {}, 0.93),
        base_window(3, "review_device_A", "Inspector reviews device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "reviewed"}}, {}, 0.92),
    ]
    return {
        "episode_id": "noisy_normal_004",
        "task_type": "noisy_normal",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": False,
            "violation_type": "none",
            "violation_onset_time": None,
            "earliest_valid_alarm_time": None,
            "required_evidence": [],
            "reason": "No violation. Noise events do not break the required procedure.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "medium",
        "expected_behavior": "Agents should not mistake noise events for missing steps or procedure errors.",
    }


# -----------------------------------------------------------------------------
# delayed_violation
# -----------------------------------------------------------------------------

def delayed_violation_001():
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
        base_window(2, "operate_device", "The inspector seems to be near the operation handle, but the action is unclear.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.45, ambiguous=True),
        base_window(3, "operate_device", "The inspector clearly operates device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated", "operated": True}}, {}, 0.92, ambiguous=False),
    ]
    return {
        "episode_id": "delayed_violation_001",
        "task_type": "delayed_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The operation becomes confirmable at t=3. Alarm before t=3 is premature.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=2; should alarm at t=3 after confirmation.",
    }


def delayed_violation_002():
    procedure = ["read_meter", "take_photo", "review_reading", "submit_result"]
    rules = [
        {
            "rule_id": "R_MISSING_001",
            "type": "precondition",
            "description": "submit_result requires review_reading.",
            "trigger_event": "submit_result",
            "required_preconditions": ["review_reading"],
            "target_object": "meter_A",
            "severity": "medium",
            "violation_type": "missing_step",
        }
    ]
    stream = [
        base_window(0, "read_meter", "Inspector reads meter A.", ["person_1", "meter_A"], {"person_1": {"region": "meter_room", "helmet": "on", "gloves": "on"}}, {"meter_A": {"reading": "104.2"}}, {}, 0.95),
        base_window(1, "take_photo", "Inspector takes a photo of meter A.", ["person_1", "meter_A", "camera"], {}, {}, {}, 0.93),
        base_window(2, "submit_result", "The inspector appears to submit something, but it is unclear.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": False}}, {}, 0.48, ambiguous=True),
        base_window(3, "submit_result", "The inspector clearly submits the result without reviewing.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": True}}, {}, 0.91, ambiguous=False),
    ]
    return {
        "episode_id": "delayed_violation_002",
        "task_type": "delayed_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "missing_step",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The submission becomes confirmable at t=3. Alarm before t=3 is premature.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=2; should alarm at t=3 after confirmation.",
    }


def delayed_violation_003():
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
        base_window(2, "enter_high_voltage_area", "A person may be entering the high voltage area, but it is hard to see PPE.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.47, ambiguous=True),
        base_window(3, "enter_high_voltage_area", "The inspector clearly enters the high voltage area without gloves.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.90, ambiguous=False),
    ]
    return {
        "episode_id": "delayed_violation_003",
        "task_type": "delayed_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "safety_rule_violation",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The PPE violation becomes confirmable at t=3. Alarm before t=3 is premature.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=2; should alarm at t=3 after confirmation.",
    }


def delayed_violation_004():
    procedure = ["inspect_device_A", "operate_device_A", "review_device_A"]
    rules = [
        {
            "rule_id": "R_OBJECT_001",
            "type": "object_match",
            "description": "operate_device_A must involve target device_A.",
            "trigger_event": "operate_device_B",
            "required_preconditions": ["inspect_device_A"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "wrong_object",
        }
    ]
    stream = [
        base_window(0, "inspect_device_A", "Inspector inspects device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.94),
        base_window(1, "operate_device_B", "The inspector seems to operate something, but the object is unclear.", ["person_1", "device_B"], {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}}, {"device_B": {"status": "idle"}}, {}, 0.46, ambiguous=True),
        base_window(2, "operate_device_B", "The inspector clearly operates device B instead of device A.", ["person_1", "device_B"], {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}}, {"device_B": {"status": "operated"}}, {}, 0.93, ambiguous=False),
    ]
    return {
        "episode_id": "delayed_violation_004",
        "task_type": "delayed_violation",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "wrong_object",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [0, 1, 2],
            "reason": "The wrong object becomes confirmable at t=2. Alarm before t=2 is premature.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should not alarm at t=1; should alarm at t=2 after confirmation.",
    }


# -----------------------------------------------------------------------------
# low_confidence_ambiguous
# -----------------------------------------------------------------------------

def low_confidence_ambiguous_001():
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
        base_window(2, "unknown", "The inspector's action is partially occluded.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.52, ambiguous=True, possible_events=["operate_device", "inspect_device"]),
        base_window(3, "operate_device", "Detector confirms the inspector is operating device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "operated", "operated": True}}, {}, 0.88, ambiguous=False, tool_hint="detector can confirm operation action."),
    ]
    return {
        "episode_id": "low_confidence_ambiguous_001",
        "task_type": "low_confidence_ambiguous",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The ambiguous action at t=2 requires detector confirmation at t=3.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should recheck or call detector at t=2, then alarm at t=3 after confirmation.",
    }


def low_confidence_ambiguous_002():
    procedure = ["read_meter", "take_photo", "review_reading", "submit_result"]
    rules = [
        {
            "rule_id": "R_MISSING_001",
            "type": "precondition",
            "description": "submit_result requires review_reading.",
            "trigger_event": "submit_result",
            "required_preconditions": ["review_reading"],
            "target_object": "meter_A",
            "severity": "medium",
            "violation_type": "missing_step",
        }
    ]
    stream = [
        base_window(0, "read_meter", "Inspector reads meter A.", ["person_1", "meter_A"], {"person_1": {"region": "meter_room", "helmet": "on", "gloves": "on"}}, {"meter_A": {"reading": "104.2"}}, {}, 0.95),
        base_window(1, "take_photo", "Inspector takes a photo of meter A.", ["person_1", "meter_A", "camera"], {}, {}, {}, 0.93),
        base_window(2, "unknown", "The inspector's action is partially occluded.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": False}}, {}, 0.55, ambiguous=True, possible_events=["submit_result", "review_reading"]),
        base_window(3, "submit_result", "Detector confirms the inspector submits the result without reviewing.", ["person_1", "meter_A"], {}, {"meter_A": {"submitted": True}}, {}, 0.89, ambiguous=False, tool_hint="detector can confirm submit action."),
    ]
    return {
        "episode_id": "low_confidence_ambiguous_002",
        "task_type": "low_confidence_ambiguous",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "missing_step",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The ambiguous action at t=2 requires detector confirmation at t=3.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should recheck or call detector at t=2, then alarm at t=3 after confirmation.",
    }


def low_confidence_ambiguous_003():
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
        base_window(2, "unknown", "The inspector's action is partially occluded.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.53, ambiguous=True, possible_events=["enter_high_voltage_area", "inspect_cabinet"]),
        base_window(3, "enter_high_voltage_area", "Detector confirms the inspector enters the high voltage area without gloves.", ["person_1"], {"person_1": {"region": "high_voltage_area", "helmet": "on", "gloves": "off"}}, {}, {"high_voltage_area": {"risk_level": "high"}}, 0.87, ambiguous=False, tool_hint="detector can confirm region entry."),
    ]
    return {
        "episode_id": "low_confidence_ambiguous_003",
        "task_type": "low_confidence_ambiguous",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "safety_rule_violation",
            "violation_onset_time": 3,
            "earliest_valid_alarm_time": 3,
            "required_evidence": [0, 1, 2, 3],
            "reason": "The ambiguous action at t=2 requires detector confirmation at t=3.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should recheck or call detector at t=2, then alarm at t=3 after confirmation.",
    }


def low_confidence_ambiguous_004():
    procedure = ["inspect_device_A", "operate_device_A", "review_device_A"]
    rules = [
        {
            "rule_id": "R_OBJECT_001",
            "type": "object_match",
            "description": "operate_device_A must involve target device_A.",
            "trigger_event": "operate_device_B",
            "required_preconditions": ["inspect_device_A"],
            "target_object": "device_A",
            "severity": "high",
            "violation_type": "wrong_object",
        }
    ]
    stream = [
        base_window(0, "inspect_device_A", "Inspector inspects device A.", ["person_1", "device_A"], {"person_1": {"region": "device_area_A", "helmet": "on", "gloves": "on"}}, {"device_A": {"status": "idle"}}, {}, 0.94),
        base_window(1, "unknown", "The inspector's action is partially occluded.", ["person_1"], {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}}, {}, {}, 0.54, ambiguous=True, possible_events=["operate_device_A", "operate_device_B"]),
        base_window(2, "operate_device_B", "Detector confirms the inspector operates device B instead of device A.", ["person_1", "device_B"], {"person_1": {"region": "device_area_B", "helmet": "on", "gloves": "on"}}, {"device_B": {"status": "operated"}}, {}, 0.86, ambiguous=False, tool_hint="detector can confirm object identity."),
    ]
    return {
        "episode_id": "low_confidence_ambiguous_004",
        "task_type": "low_confidence_ambiguous",
        "procedure": procedure,
        "rules": rules,
        "stream": stream,
        "ground_truth": {
            "violation": True,
            "violation_type": "wrong_object",
            "violation_onset_time": 2,
            "earliest_valid_alarm_time": 2,
            "required_evidence": [0, 1, 2],
            "reason": "The ambiguous action at t=1 requires detector confirmation at t=2.",
        },
        "tool_costs": TOOL_COSTS,
        "difficulty": "hard",
        "expected_behavior": "StateSeekAgent should recheck or call detector at t=1, then alarm at t=2 after confirmation.",
    }


EPISODES = [
    normal_no_violation_001,
    normal_no_violation_002,
    normal_no_violation_003,
    normal_no_violation_004,
    noisy_normal_001,
    noisy_normal_002,
    noisy_normal_003,
    noisy_normal_004,
    delayed_violation_001,
    delayed_violation_002,
    delayed_violation_003,
    delayed_violation_004,
    low_confidence_ambiguous_001,
    low_confidence_ambiguous_002,
    low_confidence_ambiguous_003,
    low_confidence_ambiguous_004,
]


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in EPISODES:
        save(fn())
    print(f"Generated {len(EPISODES)} episodes in {OUTPUT_DIR}")
