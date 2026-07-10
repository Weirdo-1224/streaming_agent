import pytest

from src.env.action import DETECTOR, GET_RECENT_HISTORY, QUERY_SENSOR, ZOOM_REGION
from src.env.streaming_patrol_env import StreamingPatrolEnv


def sample_hidden_episode():
    return {
        "episode_id": "hidden_test",
        "task_type": "partial_observation_violation",
        "procedure": ["arrive_area", "operate_device"],
        "rules": [],
        "stream": [
            {
                "t": 0,
                "observation_text": "start",
                "observed_event": "arrive_area",
                "objects": [],
                "person_state": {},
                "device_state": {},
                "region_state": {},
                "confidence": 0.9,
            },
            {
                "t": 1,
                "observation_text": "occluded operation",
                "observed_event": "unknown",
                "objects": ["person_1", "device_A"],
                "person_state": {},
                "device_state": {"device_A": {"status": "operated"}},
                "region_state": {},
                "confidence": 0.4,
                "ambiguous": True,
                "possible_events": ["operate_device", "inspect_device"],
                "hidden_tool_results": {
                    "detector": {
                        "detector_name": "recognize_action",
                        "available": True,
                        "result": "operate_device",
                        "confidence": 0.92,
                        "reason": "detector confirms operation",
                    },
                    "zoom": {
                        "target": "device_A",
                        "available": True,
                        "finding": "device_A_handle_touched",
                        "confidence": 0.88,
                        "reason": "zoom confirms operation",
                    },
                    "sensor": {
                        "device_id": "device_A",
                        "available": True,
                        "reading": {"voltage": "live"},
                        "confidence": 0.95,
                        "reason": "sensor still live",
                    },
                    "history": {
                        "note": "history-only hidden result",
                    },
                },
            },
        ],
        "ground_truth": {
            "violation": True,
            "violation_type": "procedure_order_error",
            "violation_onset_time": 1,
            "earliest_valid_alarm_time": 1,
            "required_evidence": [0, 1],
            "required_tools": ["detector"],
        },
        "tool_costs": {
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
        },
    }


def test_observe_current_window_does_not_expose_hidden_or_ground_truth():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()

    obs = env.observe_current_window()
    assert "hidden_tool_results" not in obs
    assert "ground_truth" not in obs

    env.advance_time()
    obs = env.observe_current_window()
    assert "hidden_tool_results" not in obs
    assert "ground_truth" not in obs


def test_step_observe_never_returns_hidden_or_ground_truth():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    result = env.step({"type": "observe_current_window"})
    obs = result["tool_result"]
    assert "hidden_tool_results" not in obs
    assert "ground_truth" not in obs


def test_detector_returns_hidden_result_when_present():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    result = env.step({"type": DETECTOR, "detector_name": "recognize_action"})["tool_result"]
    assert result["available"] is True
    assert result["result"] == "operate_device"


def test_detector_returns_unavailable_when_absent():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()

    result = env.step({"type": DETECTOR, "detector_name": "recognize_action"})["tool_result"]
    assert result == {"available": False}


def test_zoom_region_returns_hidden_result_when_present():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    result = env.step({"type": ZOOM_REGION, "target": "device_A"})["tool_result"]
    assert result["available"] is True
    assert result["finding"] == "device_A_handle_touched"


def test_zoom_region_returns_unavailable_when_absent():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()

    result = env.step({"type": ZOOM_REGION, "target": "device_A"})["tool_result"]
    assert result == {"available": False}


def test_query_sensor_returns_hidden_result_when_present():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    result = env.step({"type": QUERY_SENSOR, "device_id": "device_A"})["tool_result"]
    assert result["available"] is True
    assert result["reading"]["voltage"] == "live"


def test_query_sensor_returns_unavailable_when_absent():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()

    result = env.step({"type": QUERY_SENSOR, "device_id": "device_A"})["tool_result"]
    assert result == {"available": False}


def test_get_recent_history_only_exposes_history_hidden_result():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    history = env.get_recent_history(10)
    assert len(history) == 2

    for item in history:
        assert "ground_truth" not in item
        if "hidden_tool_results" in item:
            assert set(item["hidden_tool_results"].keys()) == {"history"}
            assert item["hidden_tool_results"]["history"]["note"] == "history-only hidden result"


def test_get_recent_history_step_only_exposes_history_hidden_result():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    history = env.step({"type": GET_RECENT_HISTORY, "k": 10})["tool_result"]
    assert len(history) == 2

    for item in history:
        assert "ground_truth" not in item
        if "hidden_tool_results" in item:
            assert set(item["hidden_tool_results"].keys()) == {"history"}


def test_query_rule_detail_does_not_leak_hidden_results():
    env = StreamingPatrolEnv(sample_hidden_episode())
    env.reset()
    env.advance_time()

    result = env.step({"type": "query_rule_detail", "rule_id": "R1"})["tool_result"]
    assert "hidden_tool_results" not in result
    assert "sensor" not in str(result).lower() or "detector" not in str(result).lower()
